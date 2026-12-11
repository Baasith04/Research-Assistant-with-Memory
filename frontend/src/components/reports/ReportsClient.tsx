"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  AlertCircle,
  Check,
  CheckCircle2,
  FileText,
  Loader2,
  Pencil,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { useAuth } from "@/components/auth/AuthProvider";
import { ReportViewer } from "@/components/reports/ReportViewer";
import { ConfirmDialog } from "@/components/ui/ConfirmDialog";
import { useApiClient } from "@/hooks/useApiClient";
import { ApiClientError } from "@/lib/api/client";
import type {
  ReportSummaryResponse,
  SavedReportResponse,
  SourceResponse,
} from "@/types/api";

const MIN_SOURCES = 2;
const MAX_SOURCES = 10;

function makeIdempotencyKey(): string {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `rpt-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

export function ReportsClient() {
  const api = useApiClient();
  const { accessToken } = useAuth();

  const [reports, setReports] = useState<ReportSummaryResponse[]>([]);
  const [sources, setSources] = useState<SourceResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");

  // Generate form state
  const [showGenerator, setShowGenerator] = useState(false);
  const [selectedSourceIds, setSelectedSourceIds] = useState<string[]>([]);
  const [topic, setTopic] = useState("");
  const [customTitle, setCustomTitle] = useState("");
  const [generating, setGenerating] = useState(false);
  const idempotencyKeyRef = useRef<string | null>(null);

  // Active report viewer + rename/delete
  const [activeReport, setActiveReport] = useState<SavedReportResponse | null>(null);
  const [loadingReport, setLoadingReport] = useState(false);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameTitle, setRenameTitle] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<ReportSummaryResponse | null>(null);
  const [deleting, setDeleting] = useState(false);

  const loadData = useCallback(async () => {
    if (!accessToken) return;
    setLoading(true);
    setError(null);
    try {
      const [rptRes, srcRes] = await Promise.all([
        api.reports.list(100, 0),
        api.sources.list(100, 0),
      ]);
      setReports(rptRes.items);
      setSources(srcRes.items.filter((s) => s.status === "completed"));
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to load research reports."
      );
    } finally {
      setLoading(false);
    }
  }, [api, accessToken]);

  useEffect(() => {
    if (!accessToken) return;
    let active = true;
    Promise.all([api.reports.list(100, 0), api.sources.list(100, 0)])
      .then(([rptRes, srcRes]) => {
        if (!active) return;
        setReports(rptRes.items);
        setSources(srcRes.items.filter((s) => s.status === "completed"));
        setError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(
          err instanceof ApiClientError
            ? err.message
            : "Unable to load research reports."
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [api, accessToken]);

  const resetIdempotencyKey = () => {
    idempotencyKeyRef.current = null;
  };

  const toggleSource = (id: string) => {
    resetIdempotencyKey();
    setError(null);
    setSelectedSourceIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= MAX_SOURCES) {
        setError(`Select at most ${MAX_SOURCES} sources.`);
        return prev;
      }
      return [...prev, id];
    });
  };

  const handleGenerateReport = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (generating) return;

    setError(null);
    setNotice(null);
    const cleanedTopic = topic.trim();
    if (!cleanedTopic) {
      setError("Please enter a research topic and objective.");
      return;
    }
    if (selectedSourceIds.length < MIN_SOURCES || selectedSourceIds.length > MAX_SOURCES) {
      setError(
        `Please select between ${MIN_SOURCES} and ${MAX_SOURCES} completed sources.`
      );
      return;
    }

    if (!idempotencyKeyRef.current) {
      idempotencyKeyRef.current = makeIdempotencyKey();
    }

    setGenerating(true);
    try {
      const saved = await api.reports.createAndSave(
        {
          topic: cleanedTopic,
          source_ids: selectedSourceIds,
          max_chunks_per_source: 4,
          title: customTitle.trim() || null,
        },
        idempotencyKeyRef.current
      );
      setActiveReport(saved);
      resetIdempotencyKey();
      if (saved.saved && saved.id) {
        await loadData();
        setNotice(`Report "${saved.title}" generated and saved.`);
        setShowGenerator(false);
      } else {
        setNotice(
          "Report generated with insufficient evidence and was not saved to your persistent list."
        );
      }
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to generate research report."
      );
    } finally {
      setGenerating(false);
    }
  };

  const openSavedReport = async (reportId: string) => {
    setLoadingReport(true);
    setError(null);
    try {
      const full = await api.reports.get(reportId);
      setActiveReport(full);
    } catch (err) {
      setError(
        err instanceof ApiClientError ? err.message : "Unable to load saved report."
      );
    } finally {
      setLoadingReport(false);
    }
  };

  const handleRenameSubmit = async (reportId: string) => {
    const trimmed = renameTitle.trim();
    if (!trimmed) return;
    setError(null);
    try {
      const updated = await api.reports.updateTitle(reportId, { title: trimmed });
      setReports((prev) =>
        prev.map((r) => (r.id === reportId ? { ...r, title: updated.title } : r))
      );
      if (activeReport?.id === reportId) {
        setActiveReport(updated);
      }
      setRenamingId(null);
      setNotice("Report title updated.");
    } catch (err) {
      setError(
        err instanceof ApiClientError ? err.message : "Failed to rename report."
      );
    }
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    setError(null);
    setNotice(null);
    try {
      await api.reports.delete(deleteTarget.id);
      setReports((prev) => prev.filter((r) => r.id !== deleteTarget.id));
      if (activeReport?.id === deleteTarget.id) {
        setActiveReport(null);
      }
      setNotice(`Deleted "${deleteTarget.title}".`);
      setDeleteTarget(null);
    } catch (err) {
      setError(
        err instanceof ApiClientError ? err.message : "Failed to delete report."
      );
      setDeleteTarget(null);
    } finally {
      setDeleting(false);
    }
  };

  const filteredReports = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return reports;
    return reports.filter((r) => r.title.toLowerCase().includes(q));
  }, [reports, searchQuery]);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border-subtle)] pb-5">
        <div>
          <span className="inline-flex rounded-full bg-[var(--surface-pink)] px-3 py-1 text-xs font-medium text-[var(--text-primary)]">
            Structured Synthesis
          </span>
          <h1 className="font-editorial mt-3 text-3xl font-medium tracking-tight text-[var(--text-primary)]">
            Research Reports
          </h1>
          <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
            Generate, read, rename, and manage 12-section evidence-grounded research reports.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={loading}
            onClick={() => void loadData()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] px-3 py-2 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)] disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
          <button
            type="button"
            onClick={() => setShowGenerator((prev) => !prev)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent-primary)] px-4 py-2 text-xs font-medium text-white hover:bg-[var(--accent-primary-hover)]"
          >
            <Plus className="h-3.5 w-3.5" />
            {showGenerator ? "Hide Generator" : "New Report"}
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-xl border border-red-200 bg-[var(--surface-pink)] px-4 py-3 text-xs text-red-900"
        >
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {notice && (
        <div
          role="status"
          className="flex items-center gap-2 rounded-xl bg-[var(--surface-sage)] px-4 py-3 text-xs font-medium text-[var(--accent-primary)]"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {/* Report Generator Panel */}
      {showGenerator && (
        <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
          <h2 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
            Generate 12-Section Research Report
          </h2>
          <form onSubmit={handleGenerateReport} className="mt-4 space-y-4">
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="report-topic"
                  className="mb-1 block text-xs font-medium text-[var(--text-secondary)]"
                >
                  Research Topic &amp; Objective *
                </label>
                <textarea
                  id="report-topic"
                  rows={3}
                  maxLength={2000}
                  value={topic}
                  onChange={(e) => {
                    setTopic(e.target.value);
                    resetIdempotencyKey();
                  }}
                  placeholder="e.g., Synthesize WCAG 2.2 accessibility principles, WAI-ARIA roles, and implementation guidance."
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3 text-xs text-[var(--text-primary)] focus:border-[var(--accent-primary)] focus:bg-[var(--bg-primary)] focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="report-title"
                  className="mb-1 block text-xs font-medium text-[var(--text-secondary)]"
                >
                  Custom Report Title (optional)
                </label>
                <input
                  id="report-title"
                  type="text"
                  maxLength={250}
                  value={customTitle}
                  onChange={(e) => {
                    setCustomTitle(e.target.value);
                    resetIdempotencyKey();
                  }}
                  placeholder="Defaults to generated report title"
                  className="h-10 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 text-xs text-[var(--text-primary)] focus:border-[var(--accent-primary)] focus:bg-[var(--bg-primary)] focus:outline-none"
                />
                <p className="mt-2 text-[11px] text-[var(--text-muted)]">
                  Selected sources: {selectedSourceIds.length} / {MAX_SOURCES} (min{" "}
                  {MIN_SOURCES})
                </p>
              </div>
            </div>

            <div>
              <p className="mb-1.5 text-xs font-medium text-[var(--text-secondary)]">
                Select Completed Sources (2–10)
              </p>
              {sources.length === 0 ? (
                <p className="text-xs text-[var(--text-muted)]">
                  No completed sources available in Literature Vault.
                </p>
              ) : (
                <div className="grid max-h-48 gap-2 overflow-y-auto sm:grid-cols-2 lg:grid-cols-3">
                  {sources.map((src) => {
                    const checked = selectedSourceIds.includes(src.id);
                    return (
                      <label
                        key={src.id}
                        className={`flex cursor-pointer items-start gap-2 rounded-lg border p-2.5 text-xs ${
                          checked
                            ? "border-[var(--accent-primary)] bg-[var(--surface-sage)]/50"
                            : "border-[var(--border-subtle)] bg-[var(--bg-secondary)]"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleSource(src.id)}
                          className="mt-0.5 accent-[var(--accent-primary)]"
                        />
                        <span className="line-clamp-2 text-[var(--text-primary)]">
                          {src.title || src.url}
                        </span>
                      </label>
                    );
                  })}
                </div>
              )}
            </div>

            <div className="flex justify-end gap-2">
              <button
                type="button"
                disabled={generating}
                onClick={() => setShowGenerator(false)}
                className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-4 py-2 text-xs font-medium"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={generating}
                className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent-primary)] px-4 py-2 text-xs font-medium text-white hover:bg-[var(--accent-primary-hover)] disabled:opacity-60"
              >
                {generating && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {generating
                  ? "Generating & Verifying Claims..."
                  : "Generate & Save Report"}
              </button>
            </div>
          </form>
        </section>
      )}

      {/* Saved Reports List + Viewer Layout */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Saved Reports List */}
        <section className="space-y-3 lg:col-span-4">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              type="search"
              aria-label="Search saved reports"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search saved reports..."
              className="h-9 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] pl-9 pr-3 text-xs text-[var(--text-primary)] focus:border-[var(--accent-primary)] focus:outline-none"
            />
          </div>

          {loading ? (
            <div className="space-y-2.5">
              {[0, 1, 2].map((i) => (
                <div
                  key={i}
                  className="h-20 animate-pulse rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)]"
                />
              ))}
            </div>
          ) : filteredReports.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--bg-primary)] p-6 text-center">
              <FileText className="mx-auto h-6 w-6 text-[var(--text-muted)]" />
              <p className="mt-2 text-xs font-medium text-[var(--text-primary)]">
                {reports.length === 0
                  ? "No saved reports yet"
                  : "No matching reports"}
              </p>
              <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
                Click &ldquo;New Report&rdquo; to synthesize and save a 12-section report.
              </p>
            </div>
          ) : (
            <ul className="space-y-2.5">
              {filteredReports.map((rpt) => {
                const isActive = activeReport?.id === rpt.id;
                const isRenaming = renamingId === rpt.id;
                return (
                  <li
                    key={rpt.id}
                    className={`rounded-xl border p-3.5 shadow-[var(--shadow-card)] transition-colors ${
                      isActive
                        ? "border-[var(--accent-primary)] bg-[var(--surface-sage)]/40"
                        : "border-[var(--border-subtle)] bg-[var(--bg-primary)]"
                    }`}
                  >
                    {isRenaming ? (
                      <div className="flex items-center gap-1.5">
                        <input
                          type="text"
                          value={renameTitle}
                          onChange={(e) => setRenameTitle(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") void handleRenameSubmit(rpt.id);
                            if (e.key === "Escape") setRenamingId(null);
                          }}
                          className="h-7 flex-1 rounded border border-[var(--border-strong)] bg-white px-2 text-xs"
                          autoFocus
                        />
                        <button
                          type="button"
                          onClick={() => void handleRenameSubmit(rpt.id)}
                          aria-label="Save report title"
                          className="rounded p-1 text-[var(--accent-primary)] hover:bg-white"
                        >
                          <Check className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => setRenamingId(null)}
                          aria-label="Cancel rename"
                          className="rounded p-1 text-[var(--text-secondary)] hover:bg-white"
                        >
                          <X className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    ) : (
                      <>
                        <button
                          type="button"
                          onClick={() => void openSavedReport(rpt.id)}
                          className="w-full text-left"
                        >
                          <p className="line-clamp-2 text-xs font-semibold text-[var(--text-primary)]">
                            {rpt.title}
                          </p>
                          <div className="mt-1.5 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                            <span>{rpt.reference_count} references</span>
                            <span>
                              {new Date(rpt.created_at).toLocaleDateString()}
                            </span>
                          </div>
                        </button>
                        <div className="mt-2.5 flex items-center justify-end gap-1.5 border-t border-[var(--border-subtle)] pt-2">
                          <button
                            type="button"
                            onClick={() => {
                              setRenamingId(rpt.id);
                              setRenameTitle(rpt.title);
                            }}
                            aria-label={`Rename ${rpt.title}`}
                            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-[var(--text-secondary)] hover:bg-[var(--surface-sand)]"
                          >
                            <Pencil className="h-3 w-3" />
                            Rename
                          </button>
                          <button
                            type="button"
                            onClick={() => setDeleteTarget(rpt)}
                            aria-label={`Delete ${rpt.title}`}
                            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-[var(--text-secondary)] hover:bg-[var(--surface-pink)] hover:text-red-900"
                          >
                            <Trash2 className="h-3 w-3" />
                            Delete
                          </button>
                        </div>
                      </>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        {/* Report Reader */}
        <section className="lg:col-span-8">
          {loadingReport ? (
            <div className="flex h-64 items-center justify-center rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-primary)]">
              <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
                <Loader2 className="h-4 w-4 animate-spin text-[var(--accent-primary)]" />
                Loading report...
              </div>
            </div>
          ) : activeReport ? (
            <ReportViewer savedReport={activeReport} />
          ) : (
            <div className="flex h-64 flex-col items-center justify-center rounded-2xl border border-dashed border-[var(--border-strong)] bg-[var(--bg-primary)] p-8 text-center">
              <FileText className="h-8 w-8 text-[var(--text-muted)]" />
              <p className="mt-3 text-sm font-medium text-[var(--text-primary)]">
                Select a saved report or generate a new one
              </p>
              <p className="mt-1 max-w-md text-xs text-[var(--text-secondary)]">
                All 12 structured sections and traceable chunk references will open in the
                academic report reader here.
              </p>
            </div>
          )}
        </section>
      </div>

      {/* Delete Report Confirmation */}
      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete research report?"
        description={`This removes "${deleteTarget?.title || ""}" from your saved reports without deleting your Literature Vault sources or chunks.`}
        confirmLabel={deleting ? "Deleting..." : "Delete Report"}
        busy={deleting}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={() => void confirmDelete()}
      />
    </div>
  );
}
