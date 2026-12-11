"""URL validation and SSRF protection service."""

import ipaddress
import socket
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urlparse, urlunparse

from app.core.exceptions import SSRFBlockedError, ValidationError

ALLOWED_SCHEMES = frozenset({"http", "https"})

BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
        "169.254.169.254",
    }
)

BLOCKED_HOSTNAME_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".arpa",
)

# Explicit cloud metadata & special-use ranges beyond standard Python ipaddress flags
EXTRA_BLOCKED_NETWORKS = (
    ipaddress.ip_network("100.64.0.0/10"),  # Carrier-grade NAT (RFC 6598)
    ipaddress.ip_network("169.254.0.0/16"),  # Link-local / AWS/GCP/Azure metadata
    ipaddress.ip_network("fd00:ec2::/32"),  # AWS EC2 IPv6 metadata
)


@dataclass(frozen=True)
class ValidatedURL:
    """Result of validating and DNS-resolving an external URL."""

    normalized_url: str
    scheme: str
    hostname: str
    port: int
    domain: str
    resolved_ips: tuple[str, ...]


def is_ip_blocked(ip_str: str) -> bool:
    """Return True if an IP address is private, loopback, link-local, or reserved."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True

    # Unwrap IPv4-mapped IPv6 addresses (e.g., ::ffff:127.0.0.1)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped

    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
        or not addr.is_global
    ):
        return True

    for network in EXTRA_BLOCKED_NETWORKS:
        if addr in network:
            return True

    return False


def _resolve_host_ips(hostname: str, port: int) -> tuple[str, ...]:
    """Resolve hostname via system DNS and return unique IP strings."""
    try:
        addrinfo = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValidationError(f"Could not resolve hostname '{hostname}'.") from exc

    ips: list[str] = []
    seen: set[str] = set()
    for _family, _socktype, _proto, _canonname, sockaddr in addrinfo:
        ip_str = sockaddr[0]
        # Strip IPv6 zone index if present (e.g., fe80::1%eth0)
        ip_clean = ip_str.split("%", 1)[0]
        if ip_clean not in seen:
            seen.add(ip_clean)
            ips.append(ip_clean)

    if not ips:
        raise ValidationError(f"No IP addresses resolved for hostname '{hostname}'.")
    return tuple(ips)


def validate_ip_list(ips: Iterable[str], hostname: str) -> None:
    """Ensure every resolved IP for a host is a public, routable address."""
    for ip_str in ips:
        if is_ip_blocked(ip_str):
            raise SSRFBlockedError(
                f"Access to private, loopback, or internal address ({ip_str}) for '{hostname}' is blocked."
            )


def resolve_and_validate_host(hostname: str, port: int) -> tuple[str, ...]:
    """Resolve a hostname (or validate a literal IP) and return safe public IPs."""
    clean_host = hostname.strip().lower().rstrip(".")
    if not clean_host:
        raise ValidationError("URL must include a valid hostname.")

    if clean_host in BLOCKED_HOSTNAMES or clean_host.endswith(BLOCKED_HOSTNAME_SUFFIXES):
        raise SSRFBlockedError(f"Hostname '{clean_host}' is blocked for security reasons.")

    try:
        ipaddress.ip_address(clean_host)
        is_literal_ip = True
    except ValueError:
        is_literal_ip = False

    if is_literal_ip:
        if is_ip_blocked(clean_host):
            raise SSRFBlockedError(
                f"Access to private, loopback, or internal IP '{clean_host}' is blocked."
            )
        return (clean_host,)

    resolved_ips = _resolve_host_ips(clean_host, port)
    validate_ip_list(resolved_ips, clean_host)
    return resolved_ips


def validate_and_resolve_url(
    raw_url: str,
    *,
    max_length: int = 2048,
    resolve_dns: bool = True,
) -> ValidatedURL:
    """Validate URL syntax, scheme, host, and resolved IP addresses against SSRF."""
    if not isinstance(raw_url, str):
        raise ValidationError("URL must be a string.")

    url = raw_url.strip()
    if not url:
        raise ValidationError("URL cannot be empty.")

    if len(url) > max_length:
        raise ValidationError(f"URL exceeds maximum allowed length of {max_length} characters.")

    if any(ch.isspace() for ch in url):
        raise ValidationError("URL must not contain whitespace.")

    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise ValidationError("Malformed URL.") from exc

    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise ValidationError(
            f"Unsupported URL scheme '{parsed.scheme or 'none'}'. Only HTTP and HTTPS are allowed."
        )

    if parsed.username or parsed.password:
        raise ValidationError("URLs containing embedded credentials are not allowed.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise ValidationError("URL must include a valid hostname.")

    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(BLOCKED_HOSTNAME_SUFFIXES):
        raise SSRFBlockedError(f"Hostname '{hostname}' is blocked for security reasons.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValidationError("Invalid port in URL.") from exc

    if port is None:
        port = 443 if scheme == "https" else 80

    # If hostname is a literal IP address, validate it directly before DNS lookup
    try:
        ipaddress.ip_address(hostname)
        is_literal_ip = True
    except ValueError:
        is_literal_ip = False

    if is_literal_ip:
        if is_ip_blocked(hostname):
            raise SSRFBlockedError(
                f"Access to private, loopback, or internal IP '{hostname}' is blocked."
            )
        resolved_ips: tuple[str, ...] = (hostname,)
    elif resolve_dns:
        resolved_ips = _resolve_host_ips(hostname, port)
        validate_ip_list(resolved_ips, hostname)
    else:
        resolved_ips = ()

    # Normalize URL (lowercase scheme & host, drop fragment)
    netloc = hostname
    if (scheme == "http" and port != 80) or (scheme == "https" and port != 443):
        netloc = f"{hostname}:{port}"

    normalized_url = urlunparse(
        (
            scheme,
            netloc,
            parsed.path or "/",
            parsed.params,
            parsed.query,
            "",
        )
    )

    return ValidatedURL(
        normalized_url=normalized_url,
        scheme=scheme,
        hostname=hostname,
        port=port,
        domain=hostname,
        resolved_ips=resolved_ips,
    )
