"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  AlertCircle,
  ArrowRight,
  BookOpen,
  Brain,
  FileText,
  GitCompareArrows,
  MessageSquare,
  Sparkles,
} from "lucide-react";
import { useAuth } from "@/components/auth/AuthProvider";
import { useApiClient } from "@/hooks/useApiClient";
import { ApiClientError } from "@/lib/api/client";
import type {
  ConversationResponse,
  MemoryResponse,
  ReportSummaryResponse,
  SourceResponse,
} from "@/types/api";

export function MyResearchClient() {
  const api = useApiClient();
  const { accessToken } = useAuth();

  const [sources, setSources] = useState<SourceResponse[]>([]);
  const [conversations, setConversations] = useState<ConversationResponse[]>([]);
  const [reports, setReports] = useState<ReportSummaryResponse[]>([]);
  const [memories, setMemories] = useState<MemoryResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!accessToken) return;
    let active = true;
    const controller = new AbortController();

    Promise.all([
      api.sources.list(50, 0),
      api.conversations.list(50, 0),
      api.reports.list(50, 0),
      api.memories.list(true, 50, 0),
    ])
      .then(([srcRes, convRes, rptRes, memRes]) => {
        if (!active) return;
        setSources(srcRes.items);
        setConversations(convRes.items);
        setReports(rptRes.items);
        setMemories(memRes.items);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!active || controller.signal.aborted) return;
        setError(
          err instanceof ApiClientError
            ? err.message
            : "Unable to load research synthesis overview."
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [api, accessToken]);

  const completedSources = sources.filter((s) => s.status === "completed").length;

  return (
    <div className="space-y-6">
      <div className="border-b border-[var(--border-subtle)] pb-5">
        <span className="inline-flex rounded-full bg-[var(--surface-sage)] px-3 py-1 text-xs font-medium text-[var(--accent-primary)]">
          Research Synthesis Hub
        </span>
        <h1 className="font-editorial mt-3 text-3xl font-medium tracking-tight text-[var(--text-primary)]">
          My Research
        </h1>
        <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
          Navigate between your ingested literature, grounded Q&amp;A threads,
          multi-source comparisons, and saved reports.
        </p>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-xl border border-red-200 bg-[var(--surface-pink)] px-4 py-3 text-xs text-red-900"
        >
          <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Link
          href="/sources"
          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-4 shadow-[var(--shadow-card)] hover:border-[var(--border-strong)]"
        >
          <BookOpen className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true" />
          <p className="mt-3 text-xl font-semibold text-[var(--text-primary)]">
            {loading ? "—" : `${completedSources} / ${sources.length}`}
          </p>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Completed / Loaded Sources
          </p>
        </Link>

        <Link
          href="/conversations"
          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-4 shadow-[var(--shadow-card)] hover:border-[var(--border-strong)]"
        >
          <MessageSquare className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true" />
          <p className="mt-3 text-xl font-semibold text-[var(--text-primary)]">
            {loading ? "—" : conversations.length}
          </p>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Saved Conversations
          </p>
        </Link>

        <Link
          href="/reports"
          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-4 shadow-[var(--shadow-card)] hover:border-[var(--border-strong)]"
        >
          <FileText className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true" />
          <p className="mt-3 text-xl font-semibold text-[var(--text-primary)]">
            {loading ? "—" : reports.length}
          </p>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Saved Research Reports
          </p>
        </Link>

        <Link
          href="/memory"
          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-4 shadow-[var(--shadow-card)] hover:border-[var(--border-strong)]"
        >
          <Brain className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true" />
          <p className="mt-3 text-xl font-semibold text-[var(--text-primary)]">
            {loading ? "—" : memories.length}
          </p>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Active Personal Memories
          </p>
        </Link>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
          <h2 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
            Ask &amp; Synthesize
          </h2>
          <p className="mt-1 text-xs text-[var(--text-secondary)]">
            Query your completed sources with citation verification, or compare 2–10
            sources for agreements, contradictions, and research gaps.
          </p>
          <div className="mt-4 flex flex-wrap gap-2.5">
            <Link
              href="/assistant"
              className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent-primary)] px-3.5 py-2 text-xs font-medium text-white hover:bg-[var(--accent-primary-hover)]"
            >
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              Open AI Assistant
            </Link>
            <Link
              href="/comparisons"
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3.5 py-2 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)]"
            >
              <GitCompareArrows className="h-3.5 w-3.5" aria-hidden="true" />
              Compare Sources
            </Link>
          </div>
        </section>

        <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
          <h2 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
            Latest Report
          </h2>
          {loading ? (
            <div className="mt-3 h-14 animate-pulse rounded-lg bg-[var(--surface-sand)]" />
          ) : reports.length === 0 ? (
            <p className="mt-2 text-xs text-[var(--text-secondary)]">
              No saved reports yet. Generate a 12-section report from 2–10 sources in
              Research Reports.
            </p>
          ) : (
            <div className="mt-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3">
              <p className="text-xs font-semibold text-[var(--text-primary)]">
                {reports[0].title}
              </p>
              <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
                {reports[0].reference_count} references •{" "}
                {new Date(reports[0].created_at).toLocaleDateString()}
              </p>
              <Link
                href="/reports"
                className="mt-2 inline-flex items-center gap-1 text-xs font-medium text-[var(--accent-primary)] hover:underline"
              >
                Open Reports
                <ArrowRight className="h-3 w-3" aria-hidden="true" />
              </Link>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
