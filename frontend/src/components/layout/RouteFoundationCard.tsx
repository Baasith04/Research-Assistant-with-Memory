import Link from "next/link";
import { ArrowLeft } from "lucide-react";

interface RouteFoundationCardProps {
  title: string;
  subtitle: string;
  phaseLabel: string;
  endpoints: string[];
}

export function RouteFoundationCard({
  title,
  subtitle,
  phaseLabel,
  endpoints,
}: RouteFoundationCardProps) {
  return (
    <div className="space-y-6">
      <div className="border-b border-[var(--border-subtle)] pb-4">
        <span className="inline-flex rounded-full bg-[var(--surface-sage)] px-3 py-1 text-xs font-medium text-[var(--accent-primary)]">
          {phaseLabel}
        </span>
        <h1 className="font-editorial mt-3 text-3xl font-medium tracking-tight text-[var(--text-primary)]">
          {title}
        </h1>
        <p className="mt-1.5 text-sm text-[var(--text-secondary)]">{subtitle}</p>
      </div>

      <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-6 shadow-[var(--shadow-card)]">
        <h2 className="text-sm font-semibold text-[var(--text-primary)]">
          Planned Backend Integration
        </h2>
        <p className="mt-1 text-xs text-[var(--text-secondary)]">
          This route is scaffolded in the Phase 9A application shell and will connect to the
          following verified backend endpoints:
        </p>
        <ul className="mt-3 space-y-1.5">
          {endpoints.map((ep) => (
            <li
              key={ep}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-1.5 font-mono text-xs text-[var(--text-primary)]"
            >
              {ep}
            </li>
          ))}
        </ul>
        <div className="mt-5">
          <Link
            href="/"
            className="inline-flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3.5 py-2 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)]"
          >
            <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
            Back to Dashboard
          </Link>
        </div>
      </section>
    </div>
  );
}
