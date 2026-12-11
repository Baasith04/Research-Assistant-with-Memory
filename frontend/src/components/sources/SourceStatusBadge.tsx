import type { SourceStatus } from "@/types/api";

const STATUS_STYLES: Record<SourceStatus, string> = {
  completed: "bg-[var(--surface-sage)] text-[var(--accent-primary)]",
  processing: "bg-[var(--surface-blue)] text-[var(--text-primary)]",
  pending: "bg-[var(--surface-sand)] text-[var(--text-secondary)]",
  failed: "bg-[var(--surface-pink)] text-red-900",
};

export function SourceStatusBadge({ status }: { status: SourceStatus }) {
  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-medium capitalize ${
        STATUS_STYLES[status] ?? STATUS_STYLES.pending
      }`}
    >
      {status}
    </span>
  );
}
