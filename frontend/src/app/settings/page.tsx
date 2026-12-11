"use client";

import { useCallback, useEffect, useState } from "react";
import { CheckCircle2, RefreshCw, ServerCrash } from "lucide-react";
import { useApiClient } from "@/hooks/useApiClient";
import { API_BASE_URL, ApiClientError } from "@/lib/api/client";
import type { HealthResponse } from "@/types/api";

export default function SettingsPage() {
  const api = useApiClient();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const checkHealth = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.health();
      setHealth(res);
    } catch (err) {
      setHealth(null);
      setError(
        err instanceof ApiClientError
          ? err.message
          : "Failed to check backend health."
      );
    } finally {
      setLoading(false);
    }
  }, [api]);

  useEffect(() => {
    let active = true;
    api
      .health()
      .then((res) => {
        if (active) {
          setHealth(res);
          setError(null);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setHealth(null);
          setError(
            err instanceof ApiClientError
              ? err.message
              : "Failed to check backend health."
          );
        }
      })
      .finally(() => {
        if (active) {
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, [api]);

  return (
    <div className="space-y-6">
      <div className="border-b border-[var(--border-subtle)] pb-4">
        <span className="inline-flex rounded-full bg-[var(--surface-sage)] px-3 py-1 text-xs font-medium text-[var(--accent-primary)]">
          Backend Connectivity
        </span>
        <h1 className="font-editorial mt-3 text-3xl font-medium tracking-tight text-[var(--text-primary)]">
          Settings &amp; API Status
        </h1>
        <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
          Inspect live FastAPI backend connectivity via <code>GET /api/v1/health</code>.
        </p>
      </div>

      <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-6 shadow-[var(--shadow-card)]">
        <div className="flex items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">
              FastAPI Backend Health
            </h2>
            <p className="mt-0.5 font-mono text-xs text-[var(--text-secondary)]">
              {API_BASE_URL}
            </p>
          </div>
          <button
            type="button"
            disabled={loading}
            onClick={() => void checkHealth()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)] disabled:opacity-60"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            Refresh
          </button>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-4 flex items-start gap-2.5 rounded-lg border border-red-200 bg-[var(--surface-pink)] p-3.5 text-xs text-red-900"
          >
            <ServerCrash className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <div>
              <p className="font-medium">Backend unreachable</p>
              <p className="mt-0.5">{error}</p>
            </div>
          </div>
        )}

        {health && (
          <div className="mt-4 space-y-4">
            <div className="flex items-center gap-2 rounded-lg bg-[var(--surface-sage)] px-3.5 py-2.5 text-xs font-medium text-[var(--accent-primary)]">
              <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
              Connected — {health.service} ({health.status})
            </div>
            <dl className="grid gap-3 sm:grid-cols-3">
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3">
                <dt className="text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                  Version
                </dt>
                <dd className="mt-1 font-mono text-xs text-[var(--text-primary)]">
                  {health.version}
                </dd>
              </div>
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3">
                <dt className="text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                  Environment
                </dt>
                <dd className="mt-1 font-mono text-xs text-[var(--text-primary)]">
                  {health.environment}
                </dd>
              </div>
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3">
                <dt className="text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                  Server Timestamp
                </dt>
                <dd className="mt-1 font-mono text-xs text-[var(--text-primary)]">
                  {new Date(health.timestamp).toLocaleString()}
                </dd>
              </div>
            </dl>
          </div>
        )}
      </section>
    </div>
  );
}
