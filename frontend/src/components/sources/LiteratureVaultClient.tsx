"use client";

import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import { useSearchParams } from "next/navigation";
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  ExternalLink,
  Eye,
  Globe,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { useAuth } from "@/components/auth/AuthProvider";
import { SourceStatusBadge } from "@/components/sources/SourceStatusBadge";
import { ConfirmDialog } from "@/components/ui/ConfirmDialog";
import { useApiClient } from "@/hooks/useApiClient";
import { ApiClientError } from "@/lib/api/client";
import type {
  SourceDetailResponse,
  SourceResponse,
  SourceStatus,
} from "@/types/api";

const STATUS_FILTERS: Array<"all" | SourceStatus> = [
  "all",
  "completed",
  "processing",
  "pending",
  "failed",
];

function validateHttpUrl(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) return "Please enter a website URL.";
  if (trimmed.length > 2048) return "URL must be 2048 characters or fewer.";
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return "Only http:// and https:// URLs are supported.";
    }
    return null;
  } catch {
    return "Please enter a valid URL (e.g., https://example.com/article).";
  }
}

export function LiteratureVaultClient() {
  const api = useApiClient();
  const { accessToken } = useAuth();
  const searchParams = useSearchParams();
  const initialQuery = searchParams.get("q") ?? "";

  const [sources, setSources] = useState<SourceResponse[]>([]);
  const [chunkCounts, setChunkCounts] = useState<Record<string, number>>({});
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState<string | null>(null);

  // Add source form state
  const [urlInput, setUrlInput] = useState("");
  const [ingesting, setIngesting] = useState(false);
  const [ingestError, setIngestError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Search & filter state
  const [searchQuery, setSearchQuery] = useState(initialQuery);
  const [statusFilter, setStatusFilter] = useState<"all" | SourceStatus>("all");

  // Detail modal state
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<SourceDetailResponse | null>(
    null
  );
  const [reprocessingId, setReprocessingId] = useState<string | null>(null);

  // Delete confirmation dialog state
  const [deleteTarget, setDeleteTarget] = useState<SourceResponse | null>(null);
  const [deleting, setDeleting] = useState(false);

  const loadSources = useCallback(async () => {
    if (!accessToken) return;
    setLoading(true);
    setListError(null);
    try {
      const res = await api.sources.list(100, 0);
      setSources(res.items);
    } catch (err) {
      setListError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to load sources from the backend."
      );
    } finally {
      setLoading(false);
    }
  }, [api, accessToken]);

  useEffect(() => {
    if (!accessToken) return;
    let active = true;
    api.sources
      .list(100, 0)
      .then((res) => {
        if (active) {
          setSources(res.items);
          setListError(null);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setListError(
            err instanceof ApiClientError
              ? err.message
              : "Unable to load sources from the backend."
          );
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [api, accessToken]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setSelectedDetail(null);
        if (!deleting) setDeleteTarget(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [deleting]);

  const handleIngest = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setIngestError(null);
    setNotice(null);

    const validationError = validateHttpUrl(urlInput);
    if (validationError) {
      setIngestError(validationError);
      return;
    }

    setIngesting(true);
    try {
      const res = await api.sources.create({ url: urlInput.trim() });
      setSources((prev) => [
        res.source,
        ...prev.filter((item) => item.id !== res.source.id),
      ]);
      setChunkCounts((prev) => ({
        ...prev,
        [res.source.id]: res.chunks_created,
      }));
      setUrlInput("");
      setNotice(
        `Ingested "${res.source.title || res.source.url}" (${res.chunks_created} chunks created).`
      );
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 409) {
        setIngestError(
          `Duplicate URL: ${err.message || "This source is already in your Literature Vault."}`
        );
      } else if (err instanceof ApiClientError) {
        setIngestError(err.message);
      } else {
        setIngestError("Failed to ingest URL.");
      }
    } finally {
      setIngesting(false);
    }
  };

  const openDetails = async (source: SourceResponse) => {
    setDetailError(null);
    setDetailLoading(true);
    setSelectedDetail({
      ...source,
      chunk_count: chunkCounts[source.id] ?? 0,
    });
    try {
      const detail = await api.sources.get(source.id);
      setSelectedDetail(detail);
      setChunkCounts((prev) => ({ ...prev, [detail.id]: detail.chunk_count }));
    } catch (err) {
      setDetailError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to load source details."
      );
    } finally {
      setDetailLoading(false);
    }
  };

  const handleReprocess = async (sourceId: string) => {
    setReprocessingId(sourceId);
    setDetailError(null);
    setNotice(null);
    try {
      const res = await api.sources.reprocess(sourceId);
      setSources((prev) =>
        prev.map((item) => (item.id === sourceId ? res.source : item))
      );
      setChunkCounts((prev) => ({ ...prev, [sourceId]: res.chunks_created }));
      setSelectedDetail((prev) =>
        prev && prev.id === sourceId
          ? { ...res.source, chunk_count: res.chunks_created }
          : prev
      );
      setNotice(
        res.unchanged
          ? `Source "${res.source.title || res.source.url}" is unchanged (${res.chunks_created} chunks).`
          : `Reprocessed "${res.source.title || res.source.url}" (${res.chunks_created} chunks).`
      );
    } catch (err) {
      setDetailError(
        err instanceof ApiClientError ? err.message : "Failed to reprocess source."
      );
    } finally {
      setReprocessingId(null);
    }
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    setNotice(null);
    try {
      await api.sources.delete(deleteTarget.id);
      setSources((prev) => prev.filter((item) => item.id !== deleteTarget.id));
      if (selectedDetail?.id === deleteTarget.id) {
        setSelectedDetail(null);
      }
      setNotice(`Deleted "${deleteTarget.title || deleteTarget.url}".`);
      setDeleteTarget(null);
    } catch (err) {
      setListError(
        err instanceof ApiClientError ? err.message : "Failed to delete source."
      );
      setDeleteTarget(null);
    } finally {
      setDeleting(false);
    }
  };

  const filteredSources = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return sources.filter((src) => {
      if (statusFilter !== "all" && src.status !== statusFilter) return false;
      if (!q) return true;
      return (
        (src.title ?? "").toLowerCase().includes(q) ||
        src.url.toLowerCase().includes(q) ||
        (src.domain ?? "").toLowerCase().includes(q)
      );
    });
  }, [sources, searchQuery, statusFilter]);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border-subtle)] pb-5">
        <div>
          <span className="inline-flex rounded-full bg-[var(--surface-sage)] px-3 py-1 text-xs font-medium text-[var(--accent-primary)]">
            Literature Vault
          </span>
          <h1 className="font-editorial mt-3 text-3xl font-medium tracking-tight text-[var(--text-primary)]">
            Source Management
          </h1>
          <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
            Ingest public research URLs, inspect processing status and chunk counts, and
            manage your persistent knowledge base.
          </p>
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={() => void loadSources()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--surface-sand)] disabled:opacity-60"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
            aria-hidden="true"
          />
          Refresh
        </button>
      </div>

      {/* Add Source URL Form */}
      <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
        <h2 className="text-sm font-semibold text-[var(--text-primary)]">
          Add Website URL
        </h2>
        <p className="mt-1 text-xs text-[var(--text-secondary)]">
          Submit a public HTTP or HTTPS article or documentation URL for SSRF-validated
          scraping, chunking, and 1536-dim Gemini embedding.
        </p>

        <form onSubmit={handleIngest} className="mt-4 flex flex-col gap-2.5 sm:flex-row">
          <label htmlFor="ingest-url-input" className="sr-only">
            Research URL
          </label>
          <div className="relative flex-1">
            <Globe
              className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]"
              aria-hidden="true"
            />
            <input
              id="ingest-url-input"
              type="url"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              placeholder="https://www.w3.org/WAI/standards-guidelines/wcag/"
              disabled={ingesting}
              className="h-10 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] pl-9 pr-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:bg-[var(--bg-primary)] focus:outline-none disabled:opacity-60"
            />
          </div>
          <button
            type="submit"
            disabled={ingesting}
            className="inline-flex h-10 shrink-0 items-center justify-center gap-2 rounded-lg bg-[var(--accent-primary)] px-4 text-xs font-medium text-white transition-colors hover:bg-[var(--accent-primary-hover)] disabled:cursor-not-allowed disabled:opacity-60"
          >
            {ingesting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            {ingesting ? "Ingesting..." : "Ingest URL"}
          </button>
        </form>

        {ingestError && (
          <div
            role="alert"
            className="mt-3 flex items-start gap-2 rounded-lg border border-red-200 bg-[var(--surface-pink)] px-3 py-2.5 text-xs text-red-900"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{ingestError}</span>
          </div>
        )}

        {notice && (
          <div
            role="status"
            className="mt-3 flex items-center gap-2 rounded-lg bg-[var(--surface-sage)] px-3 py-2.5 text-xs font-medium text-[var(--accent-primary)]"
          >
            <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{notice}</span>
          </div>
        )}
      </section>

      {/* Search & Status Filters */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="relative max-w-sm flex-1">
          <Search
            className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]"
            aria-hidden="true"
          />
          <input
            type="search"
            aria-label="Search ingested sources"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search by title, domain, or URL..."
            className="h-9 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] pl-9 pr-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by status">
          {STATUS_FILTERS.map((status) => {
            const active = statusFilter === status;
            return (
              <button
                key={status}
                type="button"
                onClick={() => setStatusFilter(status)}
                className={`rounded-lg px-2.5 py-1.5 text-xs font-medium capitalize transition-colors ${
                  active
                    ? "bg-[var(--accent-primary)] text-white"
                    : "border border-[var(--border-subtle)] bg-[var(--bg-primary)] text-[var(--text-secondary)] hover:bg-[var(--surface-sand)]"
                }`}
              >
                {status}
              </button>
            );
          })}
        </div>
      </div>

      {listError && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-200 bg-[var(--surface-pink)] px-4 py-3 text-xs text-red-900"
        >
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{listError}</span>
          </div>
          <button
            type="button"
            onClick={() => void loadSources()}
            className="rounded-md border border-red-300 bg-white px-3 py-1 text-xs font-medium text-red-900 hover:bg-red-50"
          >
            Retry
          </button>
        </div>
      )}

      {/* Sources Grid */}
      {loading ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {[0, 1, 2].map((i) => (
            <div
              key={i}
              className="h-40 animate-pulse rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)]"
            />
          ))}
        </div>
      ) : filteredSources.length === 0 ? (
        <div className="rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--bg-primary)] p-8 text-center">
          <BookOpen
            className="mx-auto h-7 w-7 text-[var(--text-muted)]"
            aria-hidden="true"
          />
          <p className="mt-3 text-sm font-medium text-[var(--text-primary)]">
            {sources.length === 0
              ? "Your Literature Vault is empty"
              : "No sources match your current filter"}
          </p>
          <p className="mt-1 text-xs text-[var(--text-secondary)]">
            {sources.length === 0
              ? "Paste a public research URL above to ingest your first source."
              : "Try clearing the search query or selecting a different status filter."}
          </p>
        </div>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {filteredSources.map((src) => {
            const knownChunks = chunkCounts[src.id];
            return (
              <article
                key={src.id}
                className="flex flex-col justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-4 shadow-[var(--shadow-card)]"
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <h3 className="line-clamp-2 text-sm font-semibold text-[var(--text-primary)]">
                      {src.title || src.url}
                    </h3>
                    <SourceStatusBadge status={src.status} />
                  </div>

                  <p className="mt-1.5 text-xs text-[var(--text-secondary)]">
                    {src.domain || "unknown domain"}
                  </p>

                  <a
                    href={src.url}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-1 inline-flex max-w-full items-center gap-1 truncate text-[11px] text-[var(--accent-primary)] hover:underline"
                  >
                    <span className="truncate">{src.url}</span>
                    <ExternalLink className="h-3 w-3 shrink-0" aria-hidden="true" />
                  </a>

                  {src.error_message && (
                    <p className="mt-2 rounded-md bg-[var(--surface-pink)] px-2.5 py-1.5 text-[11px] text-red-900">
                      {src.error_message}
                    </p>
                  )}
                </div>

                <div className="mt-4 border-t border-[var(--border-subtle)] pt-3">
                  <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                    <span>Added {new Date(src.created_at).toLocaleDateString()}</span>
                    {knownChunks !== undefined && (
                      <span className="font-medium text-[var(--text-secondary)]">
                        {knownChunks} chunks
                      </span>
                    )}
                  </div>

                  <div className="mt-2.5 flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void openDetails(src)}
                      className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)]"
                    >
                      <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                      Details
                    </button>
                    <button
                      type="button"
                      onClick={() => setDeleteTarget(src)}
                      aria-label={`Delete ${src.title || src.url}`}
                      className="inline-flex items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-1.5 text-[var(--text-secondary)] hover:bg-[var(--surface-pink)] hover:text-red-900"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {/* Source Detail Modal */}
      {selectedDetail && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/30 p-4 backdrop-blur-[1px]"
          role="dialog"
          aria-modal="true"
          aria-labelledby="source-detail-title"
        >
          <div className="w-full max-w-lg rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-6 shadow-[var(--shadow-elevated)]">
            <div className="flex items-start justify-between gap-3">
              <div>
                <SourceStatusBadge status={selectedDetail.status} />
                <h2
                  id="source-detail-title"
                  className="font-editorial mt-2 text-xl font-medium text-[var(--text-primary)]"
                >
                  {selectedDetail.title || selectedDetail.url}
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setSelectedDetail(null)}
                aria-label="Close source details"
                className="rounded-md p-1.5 text-[var(--text-secondary)] hover:bg-[var(--surface-sand)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {detailError && (
              <div
                role="alert"
                className="mt-3 rounded-lg bg-[var(--surface-pink)] px-3 py-2 text-xs text-red-900"
              >
                {detailError}
              </div>
            )}

            <dl className="mt-4 space-y-2.5 text-xs">
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3">
                <dt className="text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                  URL
                </dt>
                <dd className="mt-1 break-all text-[var(--accent-primary)]">
                  <a href={selectedDetail.url} target="_blank" rel="noreferrer">
                    {selectedDetail.url}
                  </a>
                </dd>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3">
                  <dt className="text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                    Domain
                  </dt>
                  <dd className="mt-1 text-[var(--text-primary)]">
                    {selectedDetail.domain || "—"}
                  </dd>
                </div>
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3">
                  <dt className="text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                    Chunk Count
                  </dt>
                  <dd className="mt-1 font-semibold text-[var(--text-primary)]">
                    {detailLoading ? "Loading..." : selectedDetail.chunk_count}
                  </dd>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3">
                  <dt className="text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                    Created
                  </dt>
                  <dd className="mt-1 text-[var(--text-primary)]">
                    {new Date(selectedDetail.created_at).toLocaleString()}
                  </dd>
                </div>
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3">
                  <dt className="text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                    Updated
                  </dt>
                  <dd className="mt-1 text-[var(--text-primary)]">
                    {new Date(selectedDetail.updated_at).toLocaleString()}
                  </dd>
                </div>
              </div>

              {selectedDetail.content_hash && (
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3">
                  <dt className="text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                    Content Hash
                  </dt>
                  <dd className="mt-1 break-all font-mono text-[11px] text-[var(--text-secondary)]">
                    {selectedDetail.content_hash}
                  </dd>
                </div>
              )}

              {selectedDetail.error_message && (
                <div className="rounded-lg border border-red-200 bg-[var(--surface-pink)] p-3">
                  <dt className="text-[11px] font-medium uppercase tracking-wider text-red-900">
                    Ingestion Error
                  </dt>
                  <dd className="mt-1 text-red-900">{selectedDetail.error_message}</dd>
                </div>
              )}
            </dl>

            <div className="mt-5 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-4">
              <button
                type="button"
                disabled={reprocessingId === selectedDetail.id}
                onClick={() => void handleReprocess(selectedDetail.id)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3.5 py-2 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)] disabled:opacity-60"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${
                    reprocessingId === selectedDetail.id ? "animate-spin" : ""
                  }`}
                  aria-hidden="true"
                />
                {reprocessingId === selectedDetail.id ? "Reprocessing..." : "Reprocess URL"}
              </button>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    const target = selectedDetail;
                    setSelectedDetail(null);
                    setDeleteTarget(target);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-[var(--surface-pink)] px-3.5 py-2 text-xs font-medium text-red-900 hover:opacity-90"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Delete
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedDetail(null)}
                  className="rounded-lg bg-[var(--accent-primary)] px-4 py-2 text-xs font-medium text-white hover:bg-[var(--accent-primary-hover)]"
                >
                  Close
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Delete Confirmation Dialog */}
      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete source?"
        description={`This will permanently remove "${deleteTarget?.title || deleteTarget?.url || ""}" and cascade-delete all associated document chunks from your vault.`}
        confirmLabel={deleting ? "Deleting..." : "Delete Source"}
        busy={deleting}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={() => void confirmDelete()}
      />
    </div>
  );
}
