"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { BookMarked, PanelLeftClose, PanelLeftOpen, X } from "lucide-react";
import { SIDEBAR_NAV_GROUPS } from "@/lib/navigation";

interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function Sidebar({
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const pathname = usePathname();

  const isActive = (href: string) => {
    if (href === "/") return pathname === "/";
    return pathname === href || pathname.startsWith(`${href}/`);
  };

  const navContent = (isMobileDrawer: boolean) => (
    <div className="flex h-full flex-col bg-[var(--bg-sidebar)] text-[var(--text-primary)]">
      {/* Brand / Collapse row */}
      <div className="flex h-14 items-center justify-between border-b border-[var(--border-subtle)] px-3.5">
        <Link
          href="/"
          onClick={isMobileDrawer ? onCloseMobile : undefined}
          className="flex items-center gap-2.5 overflow-hidden"
        >
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[var(--accent-primary)] text-white shadow-xs">
            <BookMarked className="h-4 w-4" aria-hidden="true" />
          </span>
          {(!collapsed || isMobileDrawer) && (
            <span className="truncate text-sm font-semibold tracking-tight text-[var(--text-primary)]">
              Research Assistant
            </span>
          )}
        </Link>

        {isMobileDrawer ? (
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="rounded-md p-1.5 text-[var(--text-secondary)] hover:bg-[var(--surface-sand)] hover:text-[var(--text-primary)]"
          >
            <X className="h-4 w-4" />
          </button>
        ) : (
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="hidden rounded-md p-1.5 text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-sand)] hover:text-[var(--text-primary)] lg:inline-flex"
          >
            {collapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <PanelLeftClose className="h-4 w-4" />
            )}
          </button>
        )}
      </div>

      {/* Navigation groups */}
      <nav aria-label="Workspace navigation" className="flex-1 overflow-y-auto px-2.5 py-4">
        <div className="space-y-6">
          {SIDEBAR_NAV_GROUPS.map((group) => (
            <div key={group.title}>
              {(!collapsed || isMobileDrawer) && (
                <p className="mb-1.5 px-2.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  {group.title}
                </p>
              )}
              <ul className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const active = isActive(item.href);
                  return (
                    <li key={item.href}>
                      <Link
                        href={item.href}
                        onClick={isMobileDrawer ? onCloseMobile : undefined}
                        title={collapsed && !isMobileDrawer ? item.label : undefined}
                        aria-current={active ? "page" : undefined}
                        className={`group flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm transition-colors ${
                          active
                            ? "bg-[var(--surface-sage)] font-medium text-[var(--accent-primary)]"
                            : "text-[var(--text-secondary)] hover:bg-[var(--surface-sand)] hover:text-[var(--text-primary)]"
                        } ${collapsed && !isMobileDrawer ? "justify-center px-2" : ""}`}
                      >
                        <Icon
                          className={`h-4 w-4 shrink-0 ${
                            active
                              ? "text-[var(--accent-primary)]"
                              : "text-[var(--text-secondary)] group-hover:text-[var(--text-primary)]"
                          }`}
                          aria-hidden="true"
                        />
                        {(!collapsed || isMobileDrawer) && (
                          <span className="truncate">{item.label}</span>
                        )}
                      </Link>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </div>
      </nav>

      {/* Bottom workspace status */}
      {(!collapsed || isMobileDrawer) && (
        <div className="border-t border-[var(--border-subtle)] p-3">
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] px-3 py-2.5">
            <p className="text-xs font-medium text-[var(--text-primary)]">
              Academic Workspace
            </p>
            <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
              Stage 2 • Phase 9A Shell
            </p>
          </div>
        </div>
      )}
    </div>
  );

  return (
    <>
      {/* Desktop persistent sidebar */}
      <aside
        className={`hidden shrink-0 border-r border-[var(--border-subtle)] transition-[width] duration-200 lg:block ${
          collapsed ? "w-16" : "w-64"
        }`}
      >
        {navContent(false)}
      </aside>

      {/* Mobile navigation drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden" role="dialog" aria-modal="true">
          <div
            className="fixed inset-0 bg-black/25 backdrop-blur-[1px]"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative z-10 h-full w-72 max-w-[82vw] border-r border-[var(--border-subtle)] shadow-lg">
            {navContent(true)}
          </div>
        </div>
      )}
    </>
  );
}
