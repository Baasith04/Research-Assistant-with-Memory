"use client";

import { useEffect, useState, type FormEvent } from "react";
import { useRouter } from "next/navigation";
import { BookMarked, Loader2, Lock, Mail } from "lucide-react";
import { useAuth, type OAuthProvider } from "@/components/auth/AuthProvider";

export default function LoginPage() {
  const router = useRouter();
  const {
    user,
    loading: authLoading,
    isConfigured,
    signInWithPassword,
    signUpWithPassword,
    signInWithOAuth,
  } = useAuth();

  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [oauthPending, setOauthPending] = useState<OAuthProvider | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    if (!authLoading && user) {
      router.replace("/");
    }
  }, [authLoading, user, router]);

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setError(null);
    setNotice(null);

    if (!email.trim() || !email.includes("@")) {
      setError("Please enter a valid email address.");
      return;
    }
    if (password.length < 6) {
      setError("Password must be at least 6 characters.");
      return;
    }

    setSubmitting(true);
    try {
      if (mode === "signin") {
        const res = await signInWithPassword(email, password);
        if (res.error) {
          setError(res.error);
        } else {
          router.replace("/");
        }
      } else {
        const res = await signUpWithPassword(email, password);
        if (res.error) {
          setError(res.error);
        } else if (res.requiresEmailConfirmation) {
          setNotice(
            "Registration succeeded. Please check your inbox to confirm your email address before signing in."
          );
        } else {
          router.replace("/");
        }
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleOAuth = async (provider: OAuthProvider) => {
    setError(null);
    setNotice(null);
    setOauthPending(provider);
    const res = await signInWithOAuth(provider);
    if (res.error) {
      setError(res.error);
      setOauthPending(null);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-[var(--bg-secondary)] px-4 py-10">
      <div className="w-full max-w-md rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-7 shadow-[var(--shadow-elevated)]">
        {/* Brand */}
        <div className="flex items-center gap-2.5">
          <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-[var(--accent-primary)] text-white">
            <BookMarked className="h-4 w-4" aria-hidden="true" />
          </span>
          <div>
            <p className="text-sm font-semibold text-[var(--text-primary)]">
              Research Assistant
            </p>
            <p className="text-[11px] text-[var(--text-secondary)]">
              Academic Research Workspace
            </p>
          </div>
        </div>

        <h1 className="font-editorial mt-6 text-2xl font-medium text-[var(--text-primary)]">
          {mode === "signin" ? "Sign in to your workspace" : "Create your research account"}
        </h1>
        <p className="mt-1 text-xs text-[var(--text-secondary)]">
          {mode === "signin"
            ? "Access your persistent literature vault, grounded RAG assistant, and reports."
            : "Register with email and password or continue with an OAuth provider."}
        </p>

        {!isConfigured && (
          <div
            role="alert"
            className="mt-4 rounded-lg border border-[var(--border-strong)] bg-[var(--surface-pink)] p-3 text-xs text-[var(--text-primary)]"
          >
            <p className="font-medium">Supabase Auth not configured</p>
            <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
              Set <code>NEXT_PUBLIC_SUPABASE_URL</code> and{" "}
              <code>NEXT_PUBLIC_SUPABASE_ANON_KEY</code> in <code>frontend/.env.local</code>.
            </p>
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="mt-4 rounded-lg border border-red-200 bg-[var(--surface-pink)] px-3 py-2.5 text-xs text-red-900"
          >
            {error}
          </div>
        )}

        {notice && (
          <div
            role="status"
            className="mt-4 rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-sage)] px-3 py-2.5 text-xs text-[var(--text-primary)]"
          >
            {notice}
          </div>
        )}

        {/* OAuth Providers */}
        <div className="mt-5 grid grid-cols-2 gap-2.5">
          <button
            type="button"
            disabled={!isConfigured || submitting || oauthPending !== null}
            onClick={() => void handleOAuth("google")}
            className="inline-flex h-10 items-center justify-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 text-xs font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--surface-sand)] disabled:cursor-not-allowed disabled:opacity-60"
          >
            {oauthPending === "google" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : null}
            Google
          </button>
          <button
            type="button"
            disabled={!isConfigured || submitting || oauthPending !== null}
            onClick={() => void handleOAuth("github")}
            className="inline-flex h-10 items-center justify-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 text-xs font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--surface-sand)] disabled:cursor-not-allowed disabled:opacity-60"
          >
            {oauthPending === "github" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : null}
            GitHub
          </button>
        </div>

        <div className="my-5 flex items-center gap-3">
          <div className="h-px flex-1 bg-[var(--border-subtle)]" />
          <span className="text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
            or with email
          </span>
          <div className="h-px flex-1 bg-[var(--border-subtle)]" />
        </div>

        {/* Email + Password Form */}
        <form onSubmit={handleSubmit} className="space-y-3.5">
          <div>
            <label
              htmlFor="auth-email"
              className="mb-1 block text-xs font-medium text-[var(--text-primary)]"
            >
              Enter your Email
            </label>
            <div className="relative">
              <Mail
                className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]"
                aria-hidden="true"
              />
              <input
                id="auth-email"
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="researcher@university.edu"
                className="h-10 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] pl-9 pr-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:bg-[var(--bg-primary)] focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="auth-password"
              className="mb-1 block text-xs font-medium text-[var(--text-primary)]"
            >
              {mode === "signin" ? "Enter your Password" : "Create your Password"}  
            </label>
            <div className="relative">
              <Lock
                className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]"
                aria-hidden="true"
              />
              <input
                id="auth-password"
                type="password"
                autoComplete={mode === "signin" ? "current-password" : "new-password"}
                required
                minLength={6}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="At least 6 characters"
                className="h-10 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] pl-9 pr-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:bg-[var(--bg-primary)] focus:outline-none"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={!isConfigured || submitting || oauthPending !== null}
            className="inline-flex h-10 w-full items-center justify-center gap-2 rounded-lg bg-[var(--accent-primary)] px-4 text-xs font-medium text-white transition-colors hover:bg-[var(--accent-primary-hover)] disabled:cursor-not-allowed disabled:opacity-60"
          >
            {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
            {mode === "signin" ? "Sign In" : "Create Account"}
          </button>
        </form>

        <div className="mt-5 border-t border-[var(--border-subtle)] pt-4 text-center text-xs text-[var(--text-secondary)]">
          {mode === "signin" ? (
            <>
              Don&apos;t have an account?{" "}
              <button
                type="button"
                onClick={() => {
                  setMode("signup");
                  setError(null);
                  setNotice(null);
                }}
                className="font-medium text-[var(--accent-primary)] hover:underline"
              >
                Create one
              </button>
            </>
          ) : (
            <>
              Already have an account?{" "}
              <button
                type="button"
                onClick={() => {
                  setMode("signin");
                  setError(null);
                  setNotice(null);
                }}
                className="font-medium text-[var(--accent-primary)] hover:underline"
              >
                Sign in
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
