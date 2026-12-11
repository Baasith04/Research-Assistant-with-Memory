"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { LogOut, ShieldCheck, UserCircle } from "lucide-react";
import { useAuth } from "@/components/auth/AuthProvider";

export default function ProfilePage() {
  const router = useRouter();
  const { user, signOut } = useAuth();
  const [signingOut, setSigningOut] = useState(false);

  const provider =
    (user?.app_metadata?.provider as string | undefined) || "email";

  const handleSignOut = async () => {
    setSigningOut(true);
    try {
      await signOut();
      router.replace("/login");
    } finally {
      setSigningOut(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[var(--border-subtle)] pb-4">
        <span className="inline-flex rounded-full bg-[var(--surface-sage)] px-3 py-1 text-xs font-medium text-[var(--accent-primary)]">
          Authenticated Session
        </span>
        <h1 className="font-editorial mt-3 text-3xl font-medium tracking-tight text-[var(--text-primary)]">
          Profile &amp; Account
        </h1>
        <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
          Manage your Supabase Auth session used to authorize FastAPI backend requests.
        </p>
      </div>

      <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-6 shadow-[var(--shadow-card)]">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-3">
            <span className="flex h-11 w-11 items-center justify-center rounded-full bg-[var(--surface-sage)] text-[var(--accent-primary)]">
              <UserCircle className="h-6 w-6" aria-hidden="true" />
            </span>
            <div>
              <p className="text-sm font-semibold text-[var(--text-primary)]">
                {user?.email ?? "Signed-in user"}
              </p>
              <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
                Provider: <span className="capitalize">{provider}</span>
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={signingOut}
            onClick={() => void handleSignOut()}
            className="inline-flex items-center justify-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-4 py-2 text-xs font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--surface-sand)] disabled:opacity-60"
          >
            <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
            {signingOut ? "Signing out..." : "Sign out"}
          </button>
        </div>

        <dl className="mt-6 grid gap-3 border-t border-[var(--border-subtle)] pt-5 sm:grid-cols-2">
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3.5">
            <dt className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
              User ID
            </dt>
            <dd className="mt-1 break-all font-mono text-xs text-[var(--text-primary)]">
              {user?.id ?? "—"}
            </dd>
          </div>
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3.5">
            <dt className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
              Token Authorization
            </dt>
            <dd className="mt-1 flex items-center gap-1.5 text-xs text-[var(--text-primary)]">
              <ShieldCheck className="h-4 w-4 text-[var(--accent-primary)]" aria-hidden="true" />
              Active Bearer JWT attached to API requests
            </dd>
          </div>
        </dl>
      </section>
    </div>
  );
}
