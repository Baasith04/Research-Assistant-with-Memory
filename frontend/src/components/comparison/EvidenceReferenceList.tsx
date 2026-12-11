"use client";

import { useState } from "react";
import { ChevronDown, ChevronUp, ExternalLink } from "lucide-react";
import type { ComparisonChunkItem } from "@/types/api";

interface EvidenceReferenceListProps {
  references: ComparisonChunkItem[];
  label?: string;
  defaultOpen?: boolean;
}

export function EvidenceReferenceList({
  references,
  label = "Supporting Evidence",
  defaultOpen = false,
}: EvidenceReferenceListProps) {
  const [open, setOpen] = useState(defaultOpen);

  if (!references || references.length === 0) {
    return (
      <p className="text-[11px] italic text-[var(--text-muted)]">
        No chunk references attached.
      </p>
    );
  }

  return (
    <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)]">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((prev) => !prev)}
        className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)]"
      >
        <span>
          {label} ({references.length})
        </span>
        {open ? (
          <ChevronUp className="h-3.5 w-3.5 text-[var(--text-secondary)]" />
        ) : (
          <ChevronDown className="h-3.5 w-3.5 text-[var(--text-secondary)]" />
        )}
      </button>

      {open && (
        <ul className="space-y-2 border-t border-[var(--border-subtle)] p-3">
          {references.map((ref, idx) => (
            <li
              key={`${ref.chunk_id}-${idx}`}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-2.5 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium text-[var(--text-primary)]">
                  [{idx + 1}] {ref.source_title || ref.source_url}
                </span>
                <div className="flex items-center gap-2 text-[11px] text-[var(--text-muted)]">
                  <span>Chunk #{ref.chunk_index}</span>
                  <span>{(ref.similarity * 100).toFixed(0)}% match</span>
                  <a
                    href={ref.source_url}
                    target="_blank"
                    rel="noreferrer"
                    aria-label={`Open ${ref.source_title || ref.source_url}`}
                    className="text-[var(--accent-primary)] hover:underline"
                  >
                    <ExternalLink className="h-3 w-3" />
                  </a>
                </div>
              </div>
              <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                &ldquo;{ref.excerpt}&rdquo;
              </p>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
