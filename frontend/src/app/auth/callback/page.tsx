"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { Loader2 } from "lucide-react";
import { getSupabaseBrowserClient } from "@/lib/supabase/client";

export default function AuthCallbackPage() {
  const router = useRouter();
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const supabase = getSupabaseBrowserClient();
    if (!supabase) {
      router.replace("/login");
      return;
    }

    const params = new URLSearchParams(window.location.search);
    const code = params.get("code");
    const errDesc = params.get("error_description");

    if (errDesc) {
      Promise.resolve().then(() => setError(errDesc));
      return;
    }

    if (code) {
      supabase.auth
        .exchangeCodeForSession(code)
        .then(({ error: exchangeErr }) => {
          if (exchangeErr) {
            setError(exchangeErr.message);
          } else {
            router.replace("/");
          }
        })
        .catch((err: unknown) => {
          setError(err instanceof Error ? err.message : "OAuth sign-in failed.");
        });
      return;
    }

    supabase.auth.getSession().then(({ data }) => {
      if (data.session) {
        router.replace("/");
      } else {
        router.replace("/login");
      }
    });
  }, [router]);

  return (
    <div className="flex min-h-screen items-center justify-center bg-[var(--bg-secondary)] px-4">
      <div className="w-full max-w-sm rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-6 text-center shadow-[var(--shadow-card)]">
        {error ? (
          <>
            <p className="text-sm font-medium text-red-900">Authentication Error</p>
            <p className="mt-1.5 text-xs text-[var(--text-secondary)]">{error}</p>
            <button
              type="button"
              onClick={() => router.replace("/login")}
              className="mt-4 inline-flex rounded-lg bg-[var(--accent-primary)] px-4 py-2 text-xs font-medium text-white hover:bg-[var(--accent-primary-hover)]"
            >
              Return to Sign In
            </button>
          </>
        ) : (
          <div className="flex flex-col items-center gap-3">
            <Loader2
              className="h-5 w-5 animate-spin text-[var(--accent-primary)]"
              aria-hidden="true"
            />
            <p className="text-xs font-medium text-[var(--text-primary)]">
              Completing sign-in...
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
