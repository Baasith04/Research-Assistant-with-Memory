"""Safe webpage fetching service with IP-pinned SSRF protection and robots.txt compliance."""

import logging
from dataclasses import dataclass
from typing import Iterable, Optional
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import httpcore
import httpx

from app.core.exceptions import (
    BadGatewayError,
    ForbiddenError,
    GatewayTimeoutError,
    UnprocessableContentError,
)
from app.services.url_validator import (
    ValidatedURL,
    resolve_and_validate_host,
    validate_and_resolve_url,
    validate_ip_list,
)

logger = logging.getLogger(__name__)

SUPPORTED_CONTENT_TYPES = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
        "text/plain",
    }
)

ROBOTS_MAX_BYTES = 256 * 1024  # 256 KB


class SSRFSafeNetworkBackend(httpcore.AnyIOBackend):
    """Network backend that pins TCP connections to pre-validated public IPs.

    Prevents DNS rebinding by ensuring httpcore never performs a second
    uncontrolled DNS resolution when opening the socket, while preserving
    the original hostname for the HTTP Host header and TLS SNI/certificate
    verification.
    """

    def __init__(
        self,
        pinned_ips: Optional[dict[tuple[str, int], tuple[str, ...]]] = None,
        *,
        resolve_dns: bool = True,
    ) -> None:
        super().__init__()
        self._pinned_ips: dict[tuple[str, int], tuple[str, ...]] = (
            dict(pinned_ips) if pinned_ips else {}
        )
        self._resolve_dns = resolve_dns

    def pin(self, validated: ValidatedURL) -> None:
        """Record validated IP(s) for a (hostname, port) pair."""
        if validated.resolved_ips:
            validate_ip_list(validated.resolved_ips, validated.hostname)
            self._pinned_ips[(validated.hostname.lower(), validated.port)] = (
                validated.resolved_ips
            )

    def resolve_target_ip(self, host: str, port: int) -> str:
        """Return a validated public IP for (host, port); never fall back to raw host."""
        key = (host.strip().lower().rstrip("."), port)
        ips = self._pinned_ips.get(key)
        if not ips:
            if not self._resolve_dns:
                ips = resolve_and_validate_host(key[0], port)
            else:
                ips = resolve_and_validate_host(key[0], port)
            self._pinned_ips[key] = ips
        validate_ip_list(ips, key[0])
        return ips[0]

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: Optional[float] = None,
        local_address: Optional[str] = None,
        socket_options: Optional[Iterable[httpcore.SOCKET_OPTION]] = None,
    ) -> httpcore.AsyncNetworkStream:
        pinned_ip = self.resolve_target_ip(host, port)
        return await super().connect_tcp(
            pinned_ip,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


@dataclass(frozen=True)
class ScrapedPage:
    """Raw webpage fetch result."""

    final_url: str
    domain: str
    status_code: int
    content_type: str
    encoding: str
    html: str


class WebScraperService:
    """Fetches public HTML/text webpages safely via httpx with IP-pinning."""

    def __init__(
        self,
        *,
        user_agent: str,
        timeout_seconds: float = 15.0,
        max_redirects: int = 5,
        max_content_bytes: int = 5 * 1024 * 1024,
        robots_max_bytes: int = ROBOTS_MAX_BYTES,
        max_url_length: int = 2048,
        respect_robots_txt: bool = True,
        resolve_dns: bool = True,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self._user_agent = user_agent
        self._timeout = timeout_seconds
        self._max_redirects = max_redirects
        self._max_content_bytes = max_content_bytes
        self._robots_max_bytes = robots_max_bytes
        self._max_url_length = max_url_length
        self._respect_robots_txt = respect_robots_txt
        self._resolve_dns = resolve_dns
        self._custom_transport = transport

    def _build_client(
        self, backend: Optional[SSRFSafeNetworkBackend] = None
    ) -> httpx.AsyncClient:
        if self._custom_transport is not None:
            transport = self._custom_transport
        else:
            http_transport = httpx.AsyncHTTPTransport(trust_env=False)
            if backend is not None:
                http_transport._pool._network_backend = backend  # type: ignore[attr-defined]
            transport = http_transport

        return httpx.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            timeout=httpx.Timeout(self._timeout),
            headers={
                "User-Agent": self._user_agent,
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
                "Accept-Language": "en-US,en;q=0.9",
            },
            transport=transport,
        )

    async def _read_bounded_bytes(
        self, response: httpx.Response, *, max_bytes: int, resource_label: str
    ) -> bytes:
        """Stream response body up to max_bytes, aborting if exceeded."""
        content_length_hdr = response.headers.get("content-length")
        if content_length_hdr and content_length_hdr.isdigit():
            if int(content_length_hdr) > max_bytes:
                raise UnprocessableContentError(
                    f"{resource_label} exceeds the maximum allowed size."
                )

        chunks: list[bytes] = []
        total_bytes = 0
        async for chunk in response.aiter_bytes():
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise UnprocessableContentError(
                    f"{resource_label} exceeds the maximum allowed size."
                )
            chunks.append(chunk)
        return b"".join(chunks)

    async def _check_robots_txt(
        self,
        client: httpx.AsyncClient,
        validated: ValidatedURL,
        backend: SSRFSafeNetworkBackend,
    ) -> None:
        """Fetch and enforce robots.txt with SSRF, redirect, timeout, and size limits."""
        if not self._respect_robots_txt:
            return

        robots_url = f"{validated.scheme}://{validated.hostname}"
        if (validated.scheme == "http" and validated.port != 80) or (
            validated.scheme == "https" and validated.port != 443
        ):
            robots_url += f":{validated.port}"
        robots_url += "/robots.txt"

        current = validate_and_resolve_url(
            robots_url,
            max_length=self._max_url_length,
            resolve_dns=self._resolve_dns,
        )
        backend.pin(current)
        visited: set[str] = set()

        for _hop in range(self._max_redirects + 1):
            if current.normalized_url in visited:
                return
            visited.add(current.normalized_url)

            try:
                async with client.stream("GET", current.normalized_url) as resp:
                    if resp.is_redirect:
                        location = resp.headers.get("location")
                        if not location:
                            return
                        next_url = urljoin(current.normalized_url, location)
                        current = validate_and_resolve_url(
                            next_url,
                            max_length=self._max_url_length,
                            resolve_dns=self._resolve_dns,
                        )
                        backend.pin(current)
                        continue

                    if resp.status_code != 200:
                        return

                    raw_bytes = await self._read_bounded_bytes(
                        resp,
                        max_bytes=self._robots_max_bytes,
                        resource_label="robots.txt",
                    )
                    robots_text = raw_bytes.decode(resp.encoding or "utf-8", errors="replace")
                    rp = RobotFileParser()
                    rp.parse(robots_text.splitlines())
                    if not rp.can_fetch(self._user_agent, validated.normalized_url):
                        raise ForbiddenError(
                            "Fetching this URL is disallowed by the website's robots.txt policy."
                        )
                    return

            except (ForbiddenError, UnprocessableContentError):
                raise
            except httpx.TimeoutException as exc:
                raise GatewayTimeoutError(
                    f"Timed out after {self._timeout}s while fetching robots.txt."
                ) from exc
            except httpx.HTTPError:
                return

    @staticmethod
    def _parse_content_type(raw_header: str) -> str:
        return raw_header.split(";", 1)[0].strip().lower()

    async def fetch(self, validated_url: ValidatedURL) -> ScrapedPage:
        """Fetch webpage content with IP-pinning, redirect validation, and size limits."""
        backend = SSRFSafeNetworkBackend(resolve_dns=self._resolve_dns)
        current = validated_url
        backend.pin(current)
        visited_urls: set[str] = set()

        async with self._build_client(backend) as client:
            await self._check_robots_txt(client, current, backend)

            for _redirect_hop in range(self._max_redirects + 1):
                if current.normalized_url in visited_urls:
                    raise BadGatewayError("Redirect loop detected while fetching URL.")
                visited_urls.add(current.normalized_url)

                current = validate_and_resolve_url(
                    current.normalized_url,
                    max_length=self._max_url_length,
                    resolve_dns=self._resolve_dns,
                )
                backend.pin(current)

                try:
                    async with client.stream("GET", current.normalized_url) as response:
                        if response.is_redirect:
                            location = response.headers.get("location")
                            if not location:
                                raise BadGatewayError(
                                    "Upstream server returned a redirect without a Location header."
                                )
                            next_url = urljoin(current.normalized_url, location)
                            current = validate_and_resolve_url(
                                next_url,
                                max_length=self._max_url_length,
                                resolve_dns=self._resolve_dns,
                            )
                            backend.pin(current)
                            continue

                        if response.status_code in (401, 403):
                            raise ForbiddenError(
                                f"Website denied access (HTTP {response.status_code}). "
                                "Login-protected or restricted pages are not supported."
                            )
                        if response.status_code == 429:
                            raise BadGatewayError(
                                "Website rate-limited the request (HTTP 429). Please try again later."
                            )
                        if response.status_code >= 400:
                            raise BadGatewayError(
                                f"Website returned HTTP {response.status_code}."
                            )

                        content_type = self._parse_content_type(
                            response.headers.get("content-type", "")
                        )
                        if content_type and content_type not in SUPPORTED_CONTENT_TYPES:
                            raise UnprocessableContentError(
                                f"Unsupported content type '{content_type}'. "
                                "Only HTML and plain-text webpages are supported."
                            )

                        raw_bytes = await self._read_bounded_bytes(
                            response,
                            max_bytes=self._max_content_bytes,
                            resource_label="Webpage",
                        )
                        encoding = response.encoding or "utf-8"
                        try:
                            text = raw_bytes.decode(encoding, errors="replace")
                        except LookupError:
                            text = raw_bytes.decode("utf-8", errors="replace")

                        return ScrapedPage(
                            final_url=current.normalized_url,
                            domain=current.domain,
                            status_code=response.status_code,
                            content_type=content_type or "text/html",
                            encoding=encoding,
                            html=text,
                        )

                except (
                    ForbiddenError,
                    UnprocessableContentError,
                    BadGatewayError,
                    GatewayTimeoutError,
                ):
                    raise
                except httpx.TimeoutException as exc:
                    raise GatewayTimeoutError(
                        f"Timed out after {self._timeout}s while fetching '{current.normalized_url}'."
                    ) from exc
                except httpx.HTTPError as exc:
                    raise BadGatewayError(
                        f"Failed to fetch '{current.normalized_url}': {exc}"
                    ) from exc

        raise BadGatewayError(
            f"Exceeded maximum redirect limit ({self._max_redirects})."
        )
