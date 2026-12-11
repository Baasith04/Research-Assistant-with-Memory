"use client";

import { useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  Download,
  ExternalLink,
  FileDown,
  Loader2,
} from "lucide-react";
import { EvidenceReferenceList } from "@/components/comparison/EvidenceReferenceList";
import { useApiClient } from "@/hooks/useApiClient";
import { ApiClientError } from "@/lib/api/client";
import type { SavedReportResponse } from "@/types/api";

export function ReportViewer({ savedReport }: { savedReport: SavedReportResponse }) {
  const api = useApiClient();
  const { report, insufficient_evidence, insufficient_evidence_reason, saved } =
    savedReport;

  const [downloadingFormat, setDownloadingFormat] = useState<
    "pdf" | "markdown" | null
  >(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const handleDownload = async (format: "pdf" | "markdown") => {
    if (!savedReport.id || downloadingFormat !== null) return;
    setDownloadingFormat(format);
    setDownloadError(null);
    try {
      const slug = (savedReport.title || "research-report")
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "")
        .slice(0, 60) || "research-report";

      if (format === "pdf") {
        await api.reports.exportPdf(savedReport.id, `${slug}.pdf`);
      } else {
        await api.reports.exportMarkdown(savedReport.id, `${slug}.md`);
      }
    } catch (err) {
      setDownloadError(
        err instanceof ApiClientError
          ? err.message
          : `Unable to download ${format.toUpperCase()} export.`
      );
    } finally {
      setDownloadingFormat(null);
    }
  };

  return (
    <article className="space-y-6 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-6 shadow-[var(--shadow-card)] sm:p-8">
      {/* Status / Persistence Banner */}
      {insufficient_evidence && (
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-[#fef6e7] p-4 text-xs text-amber-950"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
          <div>
            <p className="font-semibold">
              Insufficient Evidence {!saved ? "(Not Persisted)" : ""}
            </p>
            <p className="mt-0.5">
              {insufficient_evidence_reason ||
                "The retrieved chunks did not contain enough grounded evidence to support a complete report."}
            </p>
          </div>
        </div>
      )}

      {/* 1. Title & 2. Topic and Objective */}
      <header className="border-b border-[var(--border-subtle)] pb-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2 text-[11px] text-[var(--text-muted)]">
            <span className="rounded-full bg-[var(--surface-sage)] px-2.5 py-0.5 font-medium text-[var(--accent-primary)]">
              {saved ? "Saved Research Report" : "Unsaved Draft"}
            </span>
            {savedReport.created_at && (
              <span>Generated {new Date(savedReport.created_at).toLocaleString()}</span>
            )}
          </div>

          {saved && savedReport.id && (
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={downloadingFormat !== null}
                onClick={() => void handleDownload("pdf")}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent-primary)] px-3 py-1.5 text-xs font-medium text-white transition-colors hover:bg-[var(--accent-primary-hover)] disabled:cursor-not-allowed disabled:opacity-60"
              >
                {downloadingFormat === "pdf" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <FileDown className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                {downloadingFormat === "pdf" ? "Preparing PDF..." : "Download PDF"}
              </button>
              <button
                type="button"
                disabled={downloadingFormat !== null}
                onClick={() => void handleDownload("markdown")}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--surface-sand)] disabled:cursor-not-allowed disabled:opacity-60"
              >
                {downloadingFormat === "markdown" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                {downloadingFormat === "markdown"
                  ? "Preparing Markdown..."
                  : "Download Markdown (.md)"}
              </button>
            </div>
          )}
        </div>

        {downloadError && (
          <div
            role="alert"
            className="mt-3 flex items-center gap-2 rounded-lg border border-red-200 bg-[var(--surface-pink)] px-3 py-2 text-xs text-red-900"
          >
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{downloadError}</span>
          </div>
        )}
        <h2 className="font-editorial mt-3 text-2xl font-medium tracking-tight text-[var(--text-primary)] sm:text-3xl">
          {savedReport.title || report.title}
        </h2>
        <div className="mt-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3.5">
          <p className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            2. Topic &amp; Objective
          </p>
          <p className="mt-1 text-sm leading-relaxed text-[var(--text-primary)]">
            {report.topic_and_objective}
          </p>
        </div>
      </header>

      {/* 3. Executive Summary */}
      <section className="space-y-2">
        <h3 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
          3. Executive Summary
        </h3>
        <p className="whitespace-pre-line text-sm leading-relaxed text-[var(--text-primary)]">
          {report.executive_summary}
        </p>
      </section>

      {/* 4. Introduction and Background */}
      <section className="space-y-2">
        <h3 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
          4. Introduction &amp; Background
        </h3>
        <p className="whitespace-pre-line text-sm leading-relaxed text-[var(--text-primary)]">
          {report.introduction_and_background}
        </p>
      </section>

      {/* 5. Individual Source Findings */}
      <section className="space-y-3">
        <h3 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
          5. Individual Source Findings ({report.individual_source_findings.length})
        </h3>
        {report.individual_source_findings.length === 0 ? (
          <p className="text-xs text-[var(--text-secondary)]">
            No individual source findings returned.
          </p>
        ) : (
          <div className="space-y-3">
            {report.individual_source_findings.map((sec) => (
              <div
                key={sec.source_id}
                className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h4 className="text-sm font-semibold text-[var(--text-primary)]">
                    {sec.source_title || sec.source_url}
                  </h4>
                  <a
                    href={sec.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-[11px] text-[var(--accent-primary)] hover:underline"
                  >
                    Source URL
                    <ExternalLink className="h-3 w-3" />
                  </a>
                </div>
                <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-secondary)]">
                  {sec.summary}
                </p>

                {sec.key_findings.length > 0 && (
                  <ul className="mt-3 space-y-2.5">
                    {sec.key_findings.map((finding, fIdx) => (
                      <li
                        key={fIdx}
                        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-3"
                      >
                        <p className="text-xs font-medium text-[var(--text-primary)]">
                          {finding.statement}
                        </p>
                        <div className="mt-2">
                          <EvidenceReferenceList references={finding.references} />
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 6. Areas of Agreement */}
      <section className="space-y-3">
        <h3 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
          6. Areas of Agreement ({report.areas_of_agreement.length})
        </h3>
        {report.areas_of_agreement.length === 0 ? (
          <p className="text-xs text-[var(--text-secondary)]">
            No areas of agreement established.
          </p>
        ) : (
          <div className="space-y-3">
            {report.areas_of_agreement.map((item, idx) => (
              <div
                key={idx}
                className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-sage)]/30 p-4"
              >
                <p className="text-sm font-semibold text-[var(--text-primary)]">
                  {item.claim}
                </p>
                <p className="mt-1 text-xs text-[var(--text-secondary)]">
                  {item.summary}
                </p>
                <div className="mt-2.5">
                  <EvidenceReferenceList references={item.supporting_references} />
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 7. Direct Contradictions */}
      <section className="space-y-3">
        <h3 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
          7. Direct Contradictions ({report.direct_contradictions.length})
        </h3>
        {report.direct_contradictions.length === 0 ? (
          <p className="text-xs text-[var(--text-secondary)]">
            No direct contradictions identified.
          </p>
        ) : (
          <div className="space-y-3">
            {report.direct_contradictions.map((item, idx) => (
              <div
                key={idx}
                className="rounded-lg border border-red-200 bg-[var(--surface-pink)]/35 p-4"
              >
                <p className="text-sm font-semibold text-[var(--text-primary)]">
                  {item.topic}
                </p>
                <p className="mt-1 text-xs text-[var(--text-secondary)]">
                  {item.summary}
                </p>
                <div className="mt-3 grid gap-3 md:grid-cols-2">
                  <div className="space-y-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-3">
                    <p className="text-[11px] font-semibold uppercase text-[var(--text-muted)]">
                      Side A
                    </p>
                    <p className="text-xs text-[var(--text-primary)]">
                      {item.side_a_position}
                    </p>
                    <EvidenceReferenceList references={item.side_a_references} />
                  </div>
                  <div className="space-y-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-3">
                    <p className="text-[11px] font-semibold uppercase text-[var(--text-muted)]">
                      Side B
                    </p>
                    <p className="text-xs text-[var(--text-primary)]">
                      {item.side_b_position}
                    </p>
                    <EvidenceReferenceList references={item.side_b_references} />
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 8. Contextual Differences */}
      <section className="space-y-3">
        <h3 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
          8. Contextual Differences ({report.contextual_differences.length})
        </h3>
        {report.contextual_differences.length === 0 ? (
          <p className="text-xs text-[var(--text-secondary)]">
            No contextual differences identified.
          </p>
        ) : (
          <div className="space-y-3">
            {report.contextual_differences.map((item, idx) => (
              <div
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
                  Basis: {item.distinction_reason}
                </p>
                <div className="mt-3 grid gap-3 md:grid-cols-2">
                  <div className="space-y-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-3">
                    <p className="text-xs text-[var(--text-primary)]">
                      {item.side_a_position}
                    </p>
                    <EvidenceReferenceList references={item.side_a_references} />
                  </div>
                  <div className="space-y-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-3">
                    <p className="text-xs text-[var(--text-primary)]">
                      {item.side_b_position}
                    </p>
                    <EvidenceReferenceList references={item.side_b_references} />
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 9. Research Gaps */}
      <section className="space-y-3">
        <h3 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
          9. Research Gaps ({report.research_gaps.length})
        </h3>
        {report.research_gaps.length === 0 ? (
          <p className="text-xs text-[var(--text-secondary)]">
            No research gaps identified.
          </p>
        ) : (
          <ul className="space-y-2.5">
            {report.research_gaps.map((gap, idx) => (
              <li
                key={idx}
                className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3.5"
              >
                <p className="text-xs font-semibold text-[var(--text-primary)]">
                  {gap.gap}
                </p>
                <p className="mt-1 text-xs text-[var(--text-secondary)]">
                  {gap.reason}
                </p>
                {gap.related_references.length > 0 && (
                  <div className="mt-2">
                    <EvidenceReferenceList references={gap.related_references} />
                  </div>
                )}
              </li>
            ))}
          </ul>
        )}
      </section>

      {/* 10. Overall Analysis */}
      <section className="space-y-2">
        <h3 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
          10. Overall Analysis
        </h3>
        <p className="whitespace-pre-line text-sm leading-relaxed text-[var(--text-primary)]">
          {report.overall_analysis}
        </p>
      </section>

      {/* 11. Conclusion */}
      <section className="space-y-2">
        <h3 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
          11. Conclusion
        </h3>
        <p className="whitespace-pre-line text-sm leading-relaxed text-[var(--text-primary)]">
          {report.conclusion}
        </p>
      </section>

      {/* 12. References */}
      <section className="space-y-3 border-t border-[var(--border-subtle)] pt-5">
        <h3 className="font-editorial text-lg font-medium text-[var(--text-primary)]">
          12. References (
          {(report.references.length > 0
            ? report.references
            : savedReport.source_references
          ).length}
          )
        </h3>
        <EvidenceReferenceList
          references={
            report.references.length > 0
              ? report.references
              : savedReport.source_references
          }
          label="Source Chunk References"
          defaultOpen
        />
      </section>
    </article>
  );
}
