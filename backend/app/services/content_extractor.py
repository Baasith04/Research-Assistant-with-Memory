"""HTML content and metadata extraction service using BeautifulSoup."""

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from bs4 import BeautifulSoup, Tag

NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "iframe",
    "svg",
    "canvas",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "button",
    "input",
    "select",
    "textarea",
)

NOISE_CLASS_OR_ID_PATTERN = re.compile(
    r"(^|[-_\s])(ad|ads|advert|advertisement|banner|cookie|consent|popup|modal|"
    r"sidebar|nav|navbar|menu|footer|header|social|share|comment|comments|"
    r"related|promo|newsletter|subscribe)([-_\s]|$)",
    re.IGNORECASE,
)

HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
BLOCK_TAGS = {"p", "li", "blockquote", "pre", "figcaption"}


@dataclass(frozen=True)
class ExtractedDocument:
    """Structured content and metadata extracted from a webpage."""

    url: str
    domain: str
    title: Optional[str]
    canonical_url: Optional[str]
    meta_description: Optional[str]
    author: Optional[str]
    publication_date: Optional[str]
    raw_text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _get_meta_content(soup: BeautifulSoup, *selectors: tuple[str, str]) -> Optional[str]:
    """Return the first non-empty meta tag content matching attribute/value pairs."""
    for attr, value in selectors:
        tag = soup.find("meta", attrs={attr: value})
        if isinstance(tag, Tag):
            content = tag.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return None


def _strip_noise_elements(root: Tag) -> None:
    """Remove scripts, styles, navigation, ads, and boilerplate elements in-place."""
    for tag in root.find_all(NOISE_TAGS):
        tag.decompose()

    for tag in list(root.find_all(True)):
        if not isinstance(tag, Tag) or tag.attrs is None:
            continue
        role = (tag.get("role") or "").lower()
        if role in {"navigation", "banner", "contentinfo", "complementary", "dialog"}:
            tag.decompose()
            continue

        classes = " ".join(tag.get("class") or [])
        elem_id = tag.get("id") or ""
        combined = f"{classes} {elem_id}".strip()
        if combined and NOISE_CLASS_OR_ID_PATTERN.search(combined):
            # Avoid removing main/article wrappers that happen to contain a noisy word
            if tag.name not in {"body", "main", "article"}:
                tag.decompose()


def _select_main_container(soup: BeautifulSoup) -> Tag:
    """Prefer <article>, <main>, or [role=main] when they contain meaningful text."""
    candidates = [
        soup.find("article"),
        soup.find("main"),
        soup.find(attrs={"role": "main"}),
    ]
    for candidate in candidates:
        if isinstance(candidate, Tag) and len(candidate.get_text(" ", strip=True)) >= 120:
            return candidate
    return soup.body if isinstance(soup.body, Tag) else soup


def _extract_structured_blocks(container: Tag) -> str:
    """Extract headings and paragraphs while preserving section and paragraph breaks."""
    blocks: list[str] = []
    seen_texts: set[str] = set()

    for elem in container.find_all(list(HEADING_TAGS | BLOCK_TAGS)):
        if not isinstance(elem, Tag):
            continue
        # Skip nested block elements already captured by an outer block if identical
        text = elem.get_text(" ", strip=True)
        if not text:
            continue

        if elem.name in HEADING_TAGS:
            level = int(elem.name[1])
            prefix = "#" * min(level, 6)
            formatted = f"{prefix} {text}"
        elif elem.name == "li":
            formatted = f"- {text}"
        else:
            formatted = text

        if formatted not in seen_texts:
            seen_texts.add(formatted)
            blocks.append(formatted)

    if blocks:
        return "\n\n".join(blocks)

    # Fallback for pages with div-based text and no semantic <p>/<h*> tags
    return container.get_text("\n", strip=True)


class ContentExtractorService:
    """Extracts meaningful article text and metadata from HTML or plain text."""

    def extract(
        self,
        *,
        html: str,
        url: str,
        domain: str,
        content_type: str = "text/html",
    ) -> ExtractedDocument:
        if content_type == "text/plain":
            return ExtractedDocument(
                url=url,
                domain=domain,
                title=None,
                canonical_url=url,
                meta_description=None,
                author=None,
                publication_date=None,
                raw_text=html,
                metadata={"content_type": content_type},
            )

        soup = BeautifulSoup(html, "lxml")

        # Title extraction: og:title -> <title> -> first <h1>
        title = _get_meta_content(soup, ("property", "og:title"), ("name", "twitter:title"))
        if not title and soup.title and soup.title.string:
            title = soup.title.string.strip()
        if not title:
            h1 = soup.find("h1")
            if isinstance(h1, Tag):
                title = h1.get_text(" ", strip=True) or None

        # Canonical URL
        canonical_url: Optional[str] = None
        canonical_tag = soup.find("link", attrs={"rel": "canonical"})
        if isinstance(canonical_tag, Tag):
            href = canonical_tag.get("href")
            if isinstance(href, str) and href.strip():
                canonical_url = href.strip()

        meta_description = _get_meta_content(
            soup,
            ("name", "description"),
            ("property", "og:description"),
            ("name", "twitter:description"),
        )
        author = _get_meta_content(
            soup,
            ("name", "author"),
            ("property", "article:author"),
            ("name", "parsely-author"),
        )
        if not author:
            rel_author = soup.find("a", attrs={"rel": "author"})
            if isinstance(rel_author, Tag):
                author = rel_author.get_text(" ", strip=True) or None

        publication_date = _get_meta_content(
            soup,
            ("property", "article:published_time"),
            ("name", "pubdate"),
            ("name", "publish_date"),
            ("name", "date"),
            ("property", "og:updated_time"),
        )
        if not publication_date:
            time_tag = soup.find("time")
            if isinstance(time_tag, Tag):
                dt = time_tag.get("datetime")
                publication_date = dt.strip() if isinstance(dt, str) and dt.strip() else None

        container = _select_main_container(soup)
        _strip_noise_elements(container)
        raw_text = _extract_structured_blocks(container)

        metadata: dict[str, Any] = {
            "content_type": content_type,
            "canonical_url": canonical_url,
            "meta_description": meta_description,
            "author": author,
            "publication_date": publication_date,
        }

        return ExtractedDocument(
            url=url,
            domain=domain,
            title=title,
            canonical_url=canonical_url,
            meta_description=meta_description,
            author=author,
            publication_date=publication_date,
            raw_text=raw_text,
            metadata=metadata,
        )
