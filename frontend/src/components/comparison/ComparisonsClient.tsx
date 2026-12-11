"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  GitCompareArrows,
  HelpCircle,
  Loader2,
  RefreshCw,
  Scale,
  Search,
  Sparkles,
} from "lucide-react";
import { useAuth } from "@/components/auth/AuthProvider";
import { EvidenceReferenceList } from "@/components/comparison/EvidenceReferenceList";
import { useApiClient } from "@/hooks/useApiClient";
import { ApiClientError } from "@/lib/api/client";
import type {
  ComparisonAnalyzeResponse,
  ComparisonRetrieveResponse,
  SourceResponse,
} from "@/types/api";

const MIN_SOURCES = 2;
const MAX_SOURCES = 10;

export function ComparisonsClient() {
  const api = useApiClient();
  const { accessToken } = useAuth();

  const [sources, setSources] = useState<SourceResponse[]>([]);
  const [sourcesLoading, setSourcesLoading] = useState(true);
  const [sourcesError, setSourcesError] = useState<string | null>(null);
  const [sourceSearch, setSourceSearch] = useState("");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);

  // Parameters
  const [topic, setTopic] = useState("");
  const [maxChunks, setMaxChunks] = useState(4);
  const [thresholdInput, setThresholdInput] = useState("");

  // Results
  const [retrieving, setRetrieving] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [retrievalResult, setRetrievalResult] =
    useState<ComparisonRetrieveResponse | null>(null);
  const [analysisResult, setAnalysisResult] =
    useState<ComparisonAnalyzeResponse | null>(null);

  const loadSources = useCallback(async () => {
    if (!accessToken) return;
    setSourcesLoading(true);
    setSourcesError(null);
    try {
      const res = await api.sources.list(100, 0);
      setSources(res.items.filter((s) => s.status === "completed"));
    } catch (err) {
      setSourcesError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to load completed sources."
      );
    } finally {
      setSourcesLoading(false);
    }
  }, [api, accessToken]);

  useEffect(() => {
    if (!accessToken) return;
    let active = true;
    api.sources
      .list(100, 0)
      .then((res) => {
        if (active) {
          setSources(res.items.filter((s) => s.status === "completed"));
          setSourcesError(null);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setSourcesError(
            err instanceof ApiClientError
              ? err.message
              : "Unable to load completed sources."
          );
        }
      })
      .finally(() => {
        if (active) setSourcesLoading(false);
      });
    return () => {
      active = false;
    };
  }, [api, accessToken]);

  const toggleSource = (id: string) => {
    setActionError(null);
    setSelectedIds((prev) => {
      if (prev.includes(id)) {
        return prev.filter((item) => item !== id);
      }
      if (prev.length >= MAX_SOURCES) {
        setActionError(`You can select at most ${MAX_SOURCES} sources.`);
        return prev;
      }
      return [...prev, id];
    });
  };

  const buildPayload = () => {
    const cleanedTopic = topic.trim();
    if (!cleanedTopic) {
      setActionError("Please enter a comparison topic or research question.");
      return null;
    }
    if (selectedIds.length < MIN_SOURCES || selectedIds.length > MAX_SOURCES) {
      setActionError(
        `Please select between ${MIN_SOURCES} and ${MAX_SOURCES} completed sources.`
      );
      return null;
    }
    let parsedThreshold: number | null = null;
    if (thresholdInput.trim()) {
      const num = Number(thresholdInput.trim());
      if (Number.isNaN(num) || num < 0 || num > 1) {
        setActionError("Match threshold must be between 0.0 and 1.0.");
        return null;
      }
      parsedThreshold = num;
    }
    return {
      topic: cleanedTopic,
      source_ids: selectedIds,
      max_chunks_per_source: maxChunks,
      match_threshold: parsedThreshold,
    };
  };

  const handleRetrieve = async () => {
    setActionError(null);
    const payload = buildPayload();
    if (!payload) return;

    setRetrieving(true);
    try {
      const res = await api.comparisons.retrieve(payload);
      setRetrievalResult(res);
    } catch (err) {
      setActionError(
        err instanceof ApiClientError
          ? err.message
          : "Comparison retrieval failed."
      );
    } finally {
      setRetrieving(false);
    }
  };

  const handleAnalyze = async () => {
    setActionError(null);
    const payload = buildPayload();
    if (!payload) return;

    setAnalyzing(true);
    try {
      const res = await api.comparisons.analyze(payload);
      setAnalysisResult(res);
    } catch (err) {
      setActionError(
        err instanceof ApiClientError
          ? err.message
          : "Comparison analysis failed."
      );
    } finally {
      setAnalyzing(false);
    }
  };

  const filteredSources = useMemo(() => {
    const q = sourceSearch.trim().toLowerCase();
    if (!q) return sources;
    return sources.filter(
      (s) =>
        (s.title ?? "").toLowerCase().includes(q) ||
        s.url.toLowerCase().includes(q) ||
        (s.domain ?? "").toLowerCase().includes(q)
    );
  }, [sources, sourceSearch]);

  const busy = retrieving || analyzing;

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border-subtle)] pb-5">
        <div>
          <span className="inline-flex rounded-full bg-[var(--surface-sage)] px-3 py-1 text-xs font-medium text-[var(--accent-primary)]">
            Multi-Source Analysis
          </span>
          <h1 className="font-editorial mt-3 text-3xl font-medium tracking-tight text-[var(--text-primary)]">
            Source Comparison Workspace
          </h1>
          <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
            Select 2–10 completed sources, inspect retrieved evidence, and analyze
            agreements, direct contradictions, contextual differences, and research gaps.
          </p>
        </div>

        <button
          type="button"
          disabled={sourcesLoading}
          onClick={() => void loadSources()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)] disabled:opacity-60"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${sourcesLoading ? "animate-spin" : ""}`}
          />
          Refresh Sources
        </button>
      </div>

      {/* Source Selection & Topic Form */}
      <div className="grid gap-5 lg:grid-cols-3">
        {/* Source Picker */}
        <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)] lg:col-span-1">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">
              1. Select Sources
            </h2>
            <span
              className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                selectedIds.length >= MIN_SOURCES && selectedIds.length <= MAX_SOURCES
                  ? "bg-[var(--surface-sage)] text-[var(--accent-primary)]"
                  : "bg-[var(--surface-sand)] text-[var(--text-secondary)]"
              }`}
            >
              {selectedIds.length} / {MAX_SOURCES} selected
            </span>
          </div>
          <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
            Choose at least {MIN_SOURCES} and at most {MAX_SOURCES} completed sources.
          </p>

          <div className="relative mt-3">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              type="search"
              aria-label="Search completed sources"
              value={sourceSearch}
              onChange={(e) => setSourceSearch(e.target.value)}
              placeholder="Search sources..."
              className="h-8 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] pl-8 pr-2.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent-primary)] focus:outline-none"
            />
          </div>

          {sourcesError && (
            <p className="mt-3 rounded-md bg-[var(--surface-pink)] p-2.5 text-xs text-red-900">
              {sourcesError}
            </p>
          )}

          {sourcesLoading ? (
            <div className="mt-3 space-y-2">
              {[0, 1, 2].map((i) => (
                <div
                  key={i}
                  className="h-11 animate-pulse rounded-lg bg-[var(--surface-sand)]"
                />
              ))}
            </div>
          ) : filteredSources.length === 0 ? (
            <p className="mt-4 text-xs text-[var(--text-secondary)]">
              No completed sources available. Ingest URLs in the Literature Vault first.
            </p>
          ) : (
            <ul className="mt-3 max-h-72 space-y-1.5 overflow-y-auto pr-1">
              {filteredSources.map((src) => {
                const checked = selectedIds.includes(src.id);
                return (
                  <li key={src.id}>
                    <label
                      className={`flex cursor-pointer items-start gap-2.5 rounded-lg border p-2.5 text-xs transition-colors ${
                        checked
                          ? "border-[var(--accent-primary)] bg-[var(--surface-sage)]/50"
                          : "border-[var(--border-subtle)] bg-[var(--bg-secondary)] hover:bg-[var(--surface-sand)]"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleSource(src.id)}
                        className="mt-0.5 accent-[var(--accent-primary)]"
                      />
                      <div className="min-w-0">
                        <p className="line-clamp-1 font-medium text-[var(--text-primary)]">
                          {src.title || src.url}
                        </p>
                        <p className="truncate text-[11px] text-[var(--text-secondary)]">
                          {src.domain || src.url}
                        </p>
                      </div>
                    </label>
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        {/* Topic & Controls */}
        <section className="flex flex-col justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)] lg:col-span-2">
          <div className="space-y-4">
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">
              2. Comparison Topic &amp; Retrieval Parameters
            </h2>

            <div>
              <label
                htmlFor="comparison-topic"
                className="mb-1 block text-xs font-medium text-[var(--text-secondary)]"
              >
                Research Topic or Comparison Question
              </label>
              <textarea
                id="comparison-topic"
                rows={3}
                maxLength={2000}
                value={topic}
                onChange={(e) => setTopic(e.target.value)}
                placeholder="e.g., Compare WCAG principles, assistive technology guidance, and scope across these W3C sources."
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:bg-[var(--bg-primary)] focus:outline-none"
              />
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="comp-max-chunks"
                  className="mb-1 block text-xs font-medium text-[var(--text-secondary)]"
                >
                  Max Chunks per Source (1–20)
                </label>
                <input
                  id="comp-max-chunks"
                  type="number"
                  min={1}
                  max={20}
                  value={maxChunks}
                  onChange={(e) =>
                    setMaxChunks(Math.min(20, Math.max(1, Number(e.target.value) || 4)))
                  }
                  className="h-9 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 text-xs text-[var(--text-primary)]"
                />
              </div>

              <div>
                <label
                  htmlFor="comp-threshold"
                  className="mb-1 block text-xs font-medium text-[var(--text-secondary)]"
                >
                  Similarity Threshold (optional, 0.0–1.0)
                </label>
                <input
                  id="comp-threshold"
                  type="text"
                  value={thresholdInput}
                  onChange={(e) => setThresholdInput(e.target.value)}
                  placeholder="Default (backend RAG_MATCH_THRESHOLD)"
                  className="h-9 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
                />
              </div>
            </div>

            {actionError && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-lg border border-red-200 bg-[var(--surface-pink)] px-3 py-2.5 text-xs text-red-900"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{actionError}</span>
              </div>
            )}
          </div>

          <div className="mt-5 flex flex-wrap items-center gap-3 border-t border-[var(--border-subtle)] pt-4">
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleRetrieve()}
              className="inline-flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-4 py-2 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)] disabled:opacity-60"
            >
              {retrieving ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <BookOpen className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
              )}
              {retrieving ? "Retrieving Evidence..." : "Retrieve Evidence"}
            </button>

            <button
              type="button"
              disabled={busy}
              onClick={() => void handleAnalyze()}
              className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent-primary)] px-4 py-2 text-xs font-medium text-white hover:bg-[var(--accent-primary-hover)] disabled:opacity-60"
            >
              {analyzing ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <GitCompareArrows className="h-3.5 w-3.5" />
              )}
              {analyzing ? "Analyzing & Grounding..." : "Run Comparison Analysis"}
            </button>
          </div>
        </section>
      </div>

      {/* Retrieved Evidence Panel */}
      {retrievalResult && (
        <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
                Retrieved Evidence ({retrievalResult.total_chunks} chunks)
              </h2>
              <p className="text-xs text-[var(--text-secondary)]">
                Topic: {retrievalResult.topic}
              </p>
            </div>
            {retrievalResult.sources_without_results.length > 0 && (
              <span className="rounded-full bg-[#fef6e7] px-3 py-1 text-[11px] font-medium text-amber-950">
                {retrievalResult.sources_without_results.length} source(s) returned no
                matching chunks
              </span>
            )}
          </div>

          <div className="mt-4 space-y-3">
            {retrievalResult.chunk_groups.map((group) => (
              <div
                key={group.source_id}
                className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3.5"
              >
                <div className="mb-2 flex items-center justify-between gap-2">
                  <p className="text-xs font-semibold text-[var(--text-primary)]">
                    {group.source_title || group.source_url}
                  </p>
                  <span className="text-[11px] text-[var(--text-secondary)]">
                    {group.chunk_count} chunk(s)
                  </span>
                </div>
                {group.chunks.length === 0 ? (
                  <p className="text-xs italic text-[var(--text-muted)]">
                    No chunks exceeded the similarity threshold for this source.
                  </p>
                ) : (
                  <EvidenceReferenceList
                    references={group.chunks}
                    label="Retrieved Excerpts"
                  />
                )}
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Comparison Analysis Results */}
      {analysisResult && (
        <section className="space-y-5">
          {analysisResult.insufficient_evidence && (
            <div
              role="status"
              className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-[#fef6e7] p-4 text-xs text-amber-950"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
              <div>
                <p className="font-semibold">Insufficient Grounded Evidence</p>
                <p className="mt-0.5">
                  {analysisResult.insufficient_evidence_reason ||
                    "Retrieved chunks did not support cross-source findings above the grounding threshold."}
                </p>
              </div>
            </div>
          )}

          {/* 1. Areas of Agreement */}
          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 text-[var(--accent-primary)]" />
              <h2 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
                1. Areas of Agreement ({analysisResult.agreements.length})
              </h2>
            </div>
            {analysisResult.agreements.length === 0 ? (
              <p className="mt-3 text-xs text-[var(--text-secondary)]">
                No cross-source agreements established by the retrieved evidence.
              </p>
            ) : (
              <div className="mt-3 space-y-3">
                {analysisResult.agreements.map((item, idx) => (
                  <article
                    key={idx}
                    className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-sage)]/30 p-4"
                  >
                    <p className="text-sm font-semibold text-[var(--text-primary)]">
                      {item.claim}
                    </p>
                    <p className="mt-1 text-xs leading-relaxed text-[var(--text-secondary)]">
                      {item.summary}
                    </p>
                    <div className="mt-3">
                      <EvidenceReferenceList references={item.supporting_references} />
                    </div>
                  </article>
                ))}
              </div>
            )}
          </div>

          {/* 2. Direct Contradictions */}
          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 text-red-800" />
              <h2 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
                2. Direct Contradictions ({analysisResult.contradictions.length})
              </h2>
            </div>
            {analysisResult.contradictions.length === 0 ? (
              <p className="mt-3 text-xs text-[var(--text-secondary)]">
                No direct contradictions detected under comparable conditions.
              </p>
            ) : (
              <div className="mt-3 space-y-3">
                {analysisResult.contradictions.map((item, idx) => (
                  <article
                    key={idx}
                    className="rounded-lg border border-red-200 bg-[var(--surface-pink)]/40 p-4"
                  >
                    <p className="text-sm font-semibold text-[var(--text-primary)]">
                      {item.topic}
                    </p>
                    <p className="mt-1 text-xs text-[var(--text-secondary)]">
                      {item.summary}
                    </p>
                    <p className="mt-1 text-[11px] text-[var(--text-muted)]">
                      Basis: {item.distinction_reason}
                    </p>
                    <div className="mt-3 grid gap-3 md:grid-cols-2">
                      <div className="space-y-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-3">
                        <p className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                          Side A Position
                        </p>
                        <p className="text-xs text-[var(--text-primary)]">
                          {item.side_a_position}
                        </p>
                        <EvidenceReferenceList
                          references={item.side_a_references}
                          label="Side A Evidence"
                        />
                      </div>
                      <div className="space-y-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-3">
                        <p className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                          Side B Position
                        </p>
                        <p className="text-xs text-[var(--text-primary)]">
                          {item.side_b_position}
                        </p>
                        <EvidenceReferenceList
                          references={item.side_b_references}
                          label="Side B Evidence"
                        />
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            )}
          </div>

          {/* 3. Contextual Differences */}
          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
            <div className="flex items-center gap-2">
              <Scale className="h-4 w-4 text-[var(--accent-primary)]" />
              <h2 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
                3. Contextual Differences ({analysisResult.contextual_differences.length})
              </h2>
            </div>
            {analysisResult.contextual_differences.length === 0 ? (
              <p className="mt-3 text-xs text-[var(--text-secondary)]">
                No contextual or scope differences flagged.
              </p>
            ) : (
              <div className="mt-3 space-y-3">
                {analysisResult.contextual_differences.map((item, idx) => (
                  <article
                    key={idx}
                    className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-blue)]/40 p-4"
                  >
                    <p className="text-sm font-semibold text-[var(--text-primary)]">
                      {item.topic}
                    </p>
                    <p className="mt-1 text-xs text-[var(--text-secondary)]">
                      {item.summary}
                    </p>
                    <p className="mt-1 text-[11px] text-[var(--text-muted)]">
                      Context difference: {item.distinction_reason}
                    </p>
                    <div className="mt-3 grid gap-3 md:grid-cols-2">
                      <div className="space-y-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-3">
                        <p className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                          Side A
                        </p>
                        <p className="text-xs text-[var(--text-primary)]">
                          {item.side_a_position}
                        </p>
                        <EvidenceReferenceList
                          references={item.side_a_references}
                          label="Side A Evidence"
                        />
                      </div>
                      <div className="space-y-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-3">
                        <p className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                          Side B
                        </p>
                        <p className="text-xs text-[var(--text-primary)]">
                          {item.side_b_position}
                        </p>
                        <EvidenceReferenceList
                          references={item.side_b_references}
                          label="Side B Evidence"
                        />
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            )}
          </div>

          {/* 4. Research Gaps */}
          <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
            <div className="flex items-center gap-2">
              <HelpCircle className="h-4 w-4 text-[var(--accent-primary)]" />
              <h2 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
                4. Research Gaps ({analysisResult.research_gaps.length})
              </h2>
            </div>
            {analysisResult.research_gaps.length === 0 ? (
              <p className="mt-3 text-xs text-[var(--text-secondary)]">
                No research gaps identified.
              </p>
            ) : (
              <div className="mt-3 space-y-3">
                {analysisResult.research_gaps.map((gap, idx) => (
                  <article
                    key={idx}
                    className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-4"
                  >
                    <p className="text-sm font-semibold text-[var(--text-primary)]">
                      {gap.gap}
                    </p>
                    <p className="mt-1 text-xs text-[var(--text-secondary)]">
                      {gap.reason}
                    </p>
                    {gap.related_references.length > 0 && (
                      <div className="mt-3">
                        <EvidenceReferenceList
                          references={gap.related_references}
                          label="Related Evidence"
                        />
                      </div>
                    )}
                  </article>
                ))}
              </div>
            )}
          </div>

          <div className="flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] px-3.5 py-2.5 text-[11px] text-[var(--text-secondary)]">
            <Sparkles className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
            <span>
              Findings shown above were screened by the backend claim-level grounding
              validator across {analysisResult.retrieved_chunks} retrieved chunk(s).
            </span>
          </div>
        </section>
      )}
    </div>
  );
}
