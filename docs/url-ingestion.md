# Phase 3: URL Ingestion, Web Scraping, Extraction & Chunking

## Ingestion Pipeline Overview

1. **Authentication (`get_current_user`)**: Extracts and verifies the Supabase Bearer JWT (`Authorization: Bearer <token>`). Every database operation uses the user-scoped Supabase client (`get_supabase_user_client`) with RLS enforced.
2. **URL Validation & SSRF Protection (`url_validator.py`)**:
   - Allows `http` and `https` only; rejects embedded credentials (`user:pass@host`) and URLs > 2048 characters.
   - Blocks `localhost`, `.local`, `.internal`, `.arpa`, and cloud metadata hostnames (`169.254.169.254`, `metadata.google.internal`).
   - Resolves DNS and validates every IP address (including IPv4-mapped IPv6) against private, loopback, link-local, multicast, reserved, unspecified, and CGNAT ranges.
3. **Web Scraping (`scraper.py`)**:
   - Uses `httpx.AsyncClient(follow_redirects=False, trust_env=False)` with an IP-pinned `SSRFSafeNetworkBackend` (`httpcore.AnyIOBackend`) so TCP connections connect only to the pre-validated public IP while preserving `Host` and TLS SNI/certificate verification (mitigating DNS rebinding).
   - Re-validates every `Location` target on redirects up to `SCRAPER_MAX_REDIRECTS` (default 5) using an explicit `resolve_dns` flag.
   - Streams `robots.txt` with a 256 KB cap, SSRF/redirect validation, and timeout enforcement when `SCRAPER_RESPECT_ROBOTS_TXT=true`.
   - Enforces `SCRAPER_TIMEOUT_SECONDS` (15s) and streaming size limit `SCRAPER_MAX_CONTENT_BYTES` (5 MB).
   - Accepts `text/html`, `application/xhtml+xml`, and `text/plain`. Returns explicit errors for HTTP 401/403, 429, 4xx/5xx, and unsupported content types.
4. **Content Extraction (`content_extractor.py`)**:
   - Uses `BeautifulSoup` + `lxml`.
   - Strips `<script>`, `<style>`, `<nav>`, `<header>`, `<footer>`, `<aside>`, forms, and ad/cookie/banner containers.
   - Prefers `<article>`, `<main>`, or `[role="main"]` and extracts structured headings (`#`..`######`), paragraphs, lists, and metadata (`title`, `canonical_url`, `meta_description`, `author`, `publication_date`).
5. **Text Cleaning (`text_cleaner.py`)**:
   - Normalizes Unicode (`NFKC`), collapses horizontal whitespace and duplicate blank lines, preserves headings and sentence punctuation, rejects empty/short content (< 25 chars), and computes a SHA-256 `content_hash`.
6. **Chunking (`chunker.py`)**:
   - Splits at heading/paragraph boundaries first, then sentence boundaries, using `tiktoken` (`cl100k_base`) with configurable `CHUNK_SIZE_TOKENS` (500), `CHUNK_OVERLAP_TOKENS` (75), and `CHUNK_MIN_TOKENS` (40).
   - Stores `chunk_index`, `content`, `token_count`, and citation metadata (`source_url`, `source_title`, `domain`, `heading`, `canonical_url`, `author`, `publication_date`).

## API Endpoints

All `/api/v1/sources` endpoints require `Authorization: Bearer <supabase_access_token>`.

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/sources` | Submit a URL for ingestion (`201 Created`, `409 Conflict` if duplicate) |
| `GET` | `/api/v1/sources` | List authenticated user's sources (`limit`, `offset`) |
| `GET` | `/api/v1/sources/{source_id}` | Get source details, status, and `chunk_count` |
| `DELETE` | `/api/v1/sources/{source_id}` | Delete source and cascade-delete chunks |
| `POST` | `/api/v1/sources/{source_id}/reprocess` | Re-fetch and re-chunk if `content_hash` changed |

### Example Request (`POST /api/v1/sources`)
```json
{
  "url": "https://example.org/articles/rag-systems"
}
```

### Example Response (`201 Created`)
```json
{
  "source": {
    "id": "550e8400-e29b-41d4-a716-446655440000",
    "url": "https://example.org/articles/rag-systems",
    "title": "Understanding RAG Systems",
    "domain": "example.org",
    "content_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "status": "completed",
    "error_message": null,
    "created_at": "2026-12-02T06:00:00Z",
    "updated_at": "2026-12-02T06:00:02Z"
  },
  "chunks_created": 4,
  "unchanged": false
}
```
