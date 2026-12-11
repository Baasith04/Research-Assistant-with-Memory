"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  AlertCircle,
  ArrowRight,
  BookOpen,
  FileText,
  GitCompareArrows,
  MessageSquare,
  Plus,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { useAuth } from "@/components/auth/AuthProvider";
import { SourceStatusBadge } from "@/components/sources/SourceStatusBadge";
import { useApiClient } from "@/hooks/useApiClient";
import { ApiClientError } from "@/lib/api/client";
import type {
  ConversationResponse,
  ReportSummaryResponse,
  SourceResponse,
} from "@/types/api";

const DASHBOARD_SECTIONS = [
  "Overview",
  "Literature",
  "Ideas & Arguments",
  "Research Roadmap",
  "Writing Tracker",
] as const;

type DashboardSection = (typeof DASHBOARD_SECTIONS)[number];

const PAGE_LIMIT = 100;

function formatLoadedCount(count: number): string {
  return count >= PAGE_LIMIT ? `${PAGE_LIMIT}+` : String(count);
}

const QUICK_ACTIONS = [
  {
    label: "Add New Source",
    description: "Ingest a public webpage URL into your vault",
    href: "/sources",
    icon: Plus,
  },
  {
    label: "Start AI Research",
    description: "Ask citation-grounded questions with memory",
    href: "/assistant",
    icon: Sparkles,
  },
  {
    label: "Compare Sources",
    description: "Identify agreements, contradictions, and gaps",
    href: "/comparisons",
    icon: GitCompareArrows,
  },
  {
    label: "Generate Report",
    description: "Synthesize a 12-section structured report",
    href: "/reports",
    icon: FileText,
  },
];

export function DashboardClient() {
  const api = useApiClient();
  const { accessToken } = useAuth();

  const [activeSection, setActiveSection] = useState<DashboardSection>("Overview");
  const [sources, setSources] = useState<SourceResponse[]>([]);
  const [conversations, setConversations] = useState<ConversationResponse[]>([]);
  const [reports, setReports] = useState<ReportSummaryResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadDashboard = useCallback(async () => {
    if (!accessToken) return;
    setLoading(true);
    setError(null);
    try {
      const [srcRes, convRes, rptRes] = await Promise.all([
        api.sources.list(PAGE_LIMIT, 0),
        api.conversations.list(PAGE_LIMIT, 0),
        api.reports.list(PAGE_LIMIT, 0),
      ]);
      setSources(srcRes.items);
      setConversations(convRes.items);
      setReports(rptRes.items);
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to load workspace data from the backend."
      );
    } finally {
      setLoading(false);
    }
  }, [api, accessToken]);

  useEffect(() => {
    if (!accessToken) return;
    let active = true;
    Promise.all([
      api.sources.list(PAGE_LIMIT, 0),
      api.conversations.list(PAGE_LIMIT, 0),
      api.reports.list(PAGE_LIMIT, 0),
    ])
      .then(([srcRes, convRes, rptRes]) => {
        if (!active) return;
        setSources(srcRes.items);
        setConversations(convRes.items);
        setReports(rptRes.items);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(
          err instanceof ApiClientError
            ? err.message
            : "Unable to load workspace data from the backend."
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [api, accessToken]);

  const overviewMetrics = [
    {
      label: "Total Sources",
      value: loading ? "—" : formatLoadedCount(sources.length),
      hint:
        sources.length >= PAGE_LIMIT
          ? `Loaded first ${PAGE_LIMIT} sources`
          : "Loaded from GET /api/v1/sources",
      icon: BookOpen,
      surfaceClass: "bg-[var(--surface-sage)] text-[var(--accent-primary)]",
      href: "/sources",
    },
    {
      label: "Conversations",
      value: loading ? "—" : formatLoadedCount(conversations.length),
      hint:
        conversations.length >= PAGE_LIMIT
          ? `Loaded first ${PAGE_LIMIT} conversations`
          : "Loaded from GET /api/v1/conversations",
      icon: MessageSquare,
      surfaceClass: "bg-[var(--surface-blue)] text-[var(--text-primary)]",
      href: "/conversations",
    },
    {
      label: "Research Reports",
      value: loading ? "—" : formatLoadedCount(reports.length),
      hint:
        reports.length >= PAGE_LIMIT
          ? `Loaded first ${PAGE_LIMIT} reports`
          : "Loaded from GET /api/v1/reports",
      icon: FileText,
      surfaceClass: "bg-[var(--surface-pink)] text-[var(--text-primary)]",
      href: "/reports",
    },
  ];

  const recentSources = sources.slice(0, 4);
  const recentConversations = conversations.slice(0, 3);
  const recentReports = reports.slice(0, 4);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-col gap-4 border-b border-[var(--border-subtle)] pb-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h1 className="font-editorial text-3xl font-medium tracking-tight text-[var(--text-primary)] sm:text-4xl">
              Your Research Workspace
            </h1>
            <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
              Organize your sources, explore ideas and develop evidence-backed research.
            </p>
          </div>
          <button
            type="button"
            disabled={loading}
            onClick={() => void loadDashboard()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--surface-sand)] disabled:opacity-60"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            Refresh
          </button>
        </div>

        {/* Top Dashboard Section Navigation */}
        <div
          role="tablist"
          aria-label="Dashboard sections"
          className="flex flex-wrap items-center gap-1.5"
        >
          {DASHBOARD_SECTIONS.map((section) => {
            const active = activeSection === section;
            return (
              <button
                key={section}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setActiveSection(section)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? "bg-[var(--accent-primary)] text-white"
                    : "border border-[var(--border-subtle)] bg-[var(--bg-primary)] text-[var(--text-secondary)] hover:bg-[var(--surface-sand)] hover:text-[var(--text-primary)]"
                }`}
              >
                {section}
              </button>
            );
          })}
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-200 bg-[var(--surface-pink)] px-4 py-3 text-xs text-red-900"
        >
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={() => void loadDashboard()}
            className="rounded-md border border-red-300 bg-white px-3 py-1 text-xs font-medium text-red-900 hover:bg-red-50"
          >
            Retry
          </button>
        </div>
      )}

      {activeSection === "Overview" ? (
        <>
          {/* Welcome / Research Identity + Quick Actions */}
          <div className="grid gap-4 lg:grid-cols-3">
            <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)] lg:col-span-2">
              <div className="inline-flex items-center gap-2 rounded-full bg-[var(--surface-sage)] px-3 py-1 text-xs font-medium text-[var(--accent-primary)]">
                Academic Research Workspace
              </div>
              <h2 className="font-editorial mt-3 text-xl font-medium text-[var(--text-primary)]">
                Welcome to your evidence-grounded workspace
              </h2>
              <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-[var(--text-secondary)]">
                Build a persistent literature vault from web sources, ask questions grounded in
                your ingested chunks, compare findings across multiple documents, and save
                structured 12-section research reports.
              </p>
              <div className="mt-4 flex flex-wrap items-center gap-3">
                <Link
                  href="/assistant"
                  className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent-primary)] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[var(--accent-primary-hover)]"
                >
                  Start Researching
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </Link>
                <Link
                  href="/sources"
                  className="inline-flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-4 py-2 text-xs font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--surface-sand)]"
                >
                  Open Literature Vault
                </Link>
              </div>
            </section>

            {/* Quick Actions */}
            <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
              <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                Quick Actions
              </h2>
              <div className="mt-3 space-y-2">
                {QUICK_ACTIONS.map((action) => {
                  const Icon = action.icon;
                  return (
                    <Link
                      key={action.label}
                      href={action.href}
                      className="flex items-start gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-2.5 transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--surface-sand)]"
                    >
                      <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[var(--bg-primary)] text-[var(--accent-primary)] shadow-xs">
                        <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                      </span>
                      <div className="min-w-0">
                        <p className="text-xs font-medium text-[var(--text-primary)]">
                          {action.label}
                        </p>
                        <p className="truncate text-[11px] text-[var(--text-secondary)]">
                          {action.description}
                        </p>
                      </div>
                    </Link>
                  );
                })}
              </div>
            </section>
          </div>

          {/* Research Overview Cards */}
          <section aria-label="Research overview metrics" className="grid gap-4 sm:grid-cols-3">
            {overviewMetrics.map((metric) => {
              const Icon = metric.icon;
              return (
                <Link
                  key={metric.label}
                  href={metric.href}
                  className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-4 shadow-[var(--shadow-card)] transition-colors hover:border-[var(--border-strong)]"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-[var(--text-secondary)]">
                      {metric.label}
                    </span>
                    <span
                      className={`flex h-8 w-8 items-center justify-center rounded-lg ${metric.surfaceClass}`}
                    >
                      <Icon className="h-4 w-4" aria-hidden="true" />
                    </span>
                  </div>
                  {loading ? (
                    <div className="mt-3 h-8 w-16 animate-pulse rounded-md bg-[var(--surface-sand)]" />
                  ) : (
                    <p className="mt-3 text-2xl font-semibold tracking-tight text-[var(--text-primary)]">
                      {metric.value}
                    </p>
                  )}
                  <p className="mt-1 text-[11px] text-[var(--text-muted)]">{metric.hint}</p>
                </Link>
              );
            })}
          </section>

          {/* Recent Activity / Literature Vault Preview / Research Insights */}
          <div className="grid gap-4 lg:grid-cols-3">
            {/* Literature Vault Preview */}
            <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                  Literature Vault Preview
                </h2>
                <Link
                  href="/sources"
                  className="text-xs font-medium text-[var(--accent-primary)] hover:underline"
                >
                  View all
                </Link>
              </div>
              {loading ? (
                <div className="mt-4 space-y-2.5">
                  {[0, 1, 2].map((i) => (
                    <div
                      key={i}
                      className="h-14 animate-pulse rounded-lg bg-[var(--surface-sand)]"
                    />
                  ))}
                </div>
              ) : recentSources.length === 0 ? (
                <div className="mt-4 rounded-lg border border-dashed border-[var(--border-strong)] bg-[var(--bg-secondary)] p-4 text-center">
                  <p className="text-xs font-medium text-[var(--text-primary)]">
                    No sources ingested yet
                  </p>
                  <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
                    Add a public research URL in the Literature Vault to start building your
                    knowledge base.
                  </p>
                </div>
              ) : (
                <ul className="mt-4 space-y-2.5">
                  {recentSources.map((src) => (
                    <li
                      key={src.id}
                      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <p className="line-clamp-1 text-xs font-medium text-[var(--text-primary)]">
                          {src.title || src.url}
                        </p>
                        <SourceStatusBadge status={src.status} />
                      </div>
                      <div className="mt-1 flex items-center justify-between text-[11px] text-[var(--text-secondary)]">
                        <span className="truncate">{src.domain || "web"}</span>
                        <span className="shrink-0">
                          {new Date(src.created_at).toLocaleDateString()}
                        </span>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            {/* Recent Research Activity (Conversations + Sources) */}
            <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                  Recent Research Activity
                </h2>
                <Link
                  href="/conversations"
                  className="text-xs font-medium text-[var(--accent-primary)] hover:underline"
                >
                  Conversations
                </Link>
              </div>
              {loading ? (
                <div className="mt-4 space-y-2.5">
                  {[0, 1, 2].map((i) => (
                    <div
                      key={i}
                      className="h-14 animate-pulse rounded-lg bg-[var(--surface-sand)]"
                    />
                  ))}
                </div>
              ) : recentConversations.length === 0 ? (
                <div className="mt-4 rounded-lg border border-dashed border-[var(--border-strong)] bg-[var(--bg-secondary)] p-4 text-center">
                  <p className="text-xs font-medium text-[var(--text-primary)]">
                    No conversations yet
                  </p>
                  <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
                    Start a research conversation to see recent threads here.
                  </p>
                </div>
              ) : (
                <ul className="mt-4 space-y-2.5">
                  {recentConversations.map((conv) => (
                    <li
                      key={conv.id}
                      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3"
                    >
                      <p className="line-clamp-1 text-xs font-medium text-[var(--text-primary)]">
                        {conv.title}
                      </p>
                      <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
                        Updated {new Date(conv.updated_at).toLocaleDateString()}
                      </p>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            {/* Research Insights (Recent Reports) */}
            <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                  Research Insights
                </h2>
                <Link
                  href="/reports"
                  className="text-xs font-medium text-[var(--accent-primary)] hover:underline"
                >
                  Reports
                </Link>
              </div>
              {loading ? (
                <div className="mt-4 space-y-2.5">
                  {[0, 1, 2].map((i) => (
                    <div
                      key={i}
                      className="h-14 animate-pulse rounded-lg bg-[var(--surface-sand)]"
                    />
                  ))}
                </div>
              ) : recentReports.length === 0 ? (
                <div className="mt-4 rounded-lg border border-dashed border-[var(--border-strong)] bg-[var(--bg-secondary)] p-4 text-center">
                  <p className="text-xs font-medium text-[var(--text-primary)]">
                    No saved reports yet
                  </p>
                  <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
                    Compare 2–10 sources or generate a structured report to review verified
                    agreements, contradictions, and gaps.
                  </p>
                </div>
              ) : (
                <ul className="mt-4 space-y-2.5">
                  {recentReports.map((rpt) => (
                    <li
                      key={rpt.id}
                      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3"
                    >
                      <p className="line-clamp-1 text-xs font-medium text-[var(--text-primary)]">
                        {rpt.title}
                      </p>
                      <div className="mt-1 flex items-center justify-between text-[11px] text-[var(--text-secondary)]">
                        <span>{rpt.reference_count} references</span>
                        <span>{new Date(rpt.created_at).toLocaleDateString()}</span>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>
        </>
      ) : (
        <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-6 shadow-[var(--shadow-card)]">
          <h2 className="font-editorial text-xl font-medium text-[var(--text-primary)]">
            {activeSection}
          </h2>
          <p className="mt-2 max-w-2xl text-sm text-[var(--text-secondary)]">
            {activeSection === "Literature" &&
              `You currently have ${sources.length} loaded source(s). Open the Literature Vault to ingest URLs, inspect chunk counts, or manage sources.`}
            {activeSection === "Ideas & Arguments" &&
              "Explore cross-source agreements, direct contradictions, contextual differences, and research gaps in Source Comparison."}
            {(activeSection === "Research Roadmap" || activeSection === "Writing Tracker") &&
              "No backend milestone or writing-tracker endpoints exist yet. No fabricated deadlines or synthetic progress metrics are displayed."}
          </p>
          <div className="mt-4">
            <Link
              href={
                activeSection === "Literature"
                  ? "/sources"
                  : activeSection === "Ideas & Arguments"
                    ? "/comparisons"
                    : "/reports"
              }
              className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent-primary)] px-4 py-2 text-xs font-medium text-white hover:bg-[var(--accent-primary-hover)]"
            >
              Go to{" "}
              {activeSection === "Literature"
                ? "Literature Vault"
                : activeSection === "Ideas & Arguments"
                  ? "Source Comparison"
                  : "Research Reports"}
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          </div>
        </section>
      )}
    </div>
  );
}
