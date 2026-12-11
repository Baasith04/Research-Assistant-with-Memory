"use client";

import { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { LogOut, Menu, Search, User } from "lucide-react";
import { useAuth } from "@/components/auth/AuthProvider";

interface HeaderProps {
  onOpenMobileMenu: () => void;
}

export function Header({ onOpenMobileMenu }: HeaderProps) {
  const router = useRouter();
  const { user, signOut } = useAuth();
  const [searchQuery, setSearchQuery] = useState("");
  const [signingOut, setSigningOut] = useState(false);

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
    <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-[var(--border-subtle)] bg-[var(--bg-primary)]/95 px-4 backdrop-blur-xs sm:px-6">
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="inline-flex rounded-lg border border-[var(--border-subtle)] p-2 text-[var(--text-secondary)] hover:bg-[var(--bg-secondary)] hover:text-[var(--text-primary)] lg:hidden"
        >
          <Menu className="h-4 w-4" />
        </button>

        <div className="flex min-w-0 items-center gap-2">
          <span className="truncate text-sm font-medium text-[var(--text-primary)] lg:hidden">
            Research Assistant
          </span>
          <span className="hidden text-xs font-medium text-[var(--text-secondary)] sm:inline-block">
            Workspace:
          </span>
          <span className="hidden truncate rounded-md border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-1 text-xs font-medium text-[var(--text-primary)] sm:inline-block">
            Personal Research Vault
          </span>
        </div>
      </div>

      {/* Scoped search jump to Literature Vault */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const q = searchQuery.trim();
          router.push(q ? `/sources?q=${encodeURIComponent(q)}` : "/sources");
        }}
        className="hidden max-w-sm flex-1 md:block"
      >
        <label htmlFor="workspace-search" className="sr-only">
          Search Literature Vault sources
        </label>
        <div className="relative">
          <Search
            className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]"
            aria-hidden="true"
          />
          <input
            id="workspace-search"
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search Literature Vault (Enter)..."
            className="h-9 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] pl-9 pr-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:bg-[var(--bg-primary)] focus:outline-none"
          />
        </div>
      </form>

      {/* Profile & Logout */}
      <div className="flex items-center gap-2">
        <Link
          href="/profile"
          className="inline-flex max-w-[180px] items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--surface-sand)]"
        >
          <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-[var(--surface-sage)] text-[var(--accent-primary)]">
            <User className="h-3 w-3" aria-hidden="true" />
          </span>
          <span className="hidden truncate sm:inline">
            {user?.email || "Account"}
          </span>
        </Link>

        {user && (
          <button
            type="button"
            disabled={signingOut}
            onClick={() => void handleSignOut()}
            title="Sign out"
            aria-label="Sign out"
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-sand)] hover:text-[var(--text-primary)] disabled:opacity-60"
          >
            <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
            <span className="hidden md:inline">Sign out</span>
          </button>
        )}
      </div>
    </header>
  );
}
