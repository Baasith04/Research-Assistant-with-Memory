"use client";

import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import {
  AlertCircle,
  Brain,
  CheckCircle2,
  Loader2,
  Pencil,
  Plus,
  RefreshCw,
  Search,
  ShieldAlert,
  Trash2,
  X,
} from "lucide-react";
import { useAuth } from "@/components/auth/AuthProvider";
import { ConfirmDialog } from "@/components/ui/ConfirmDialog";
import { useApiClient } from "@/hooks/useApiClient";
import { ApiClientError } from "@/lib/api/client";
import type { MemoryResponse, MemoryType } from "@/types/api";

const MEMORY_TYPES: MemoryType[] = [
  "preference",
  "profile_fact",
  "research_goal",
  "constraint",
  "domain_context",
];

const MEMORY_TYPE_LABELS: Record<MemoryType, string> = {
  preference: "Preference",
  profile_fact: "Profile Fact",
  research_goal: "Research Goal",
  constraint: "Constraint",
  domain_context: "Domain Context",
};

export function PersonalMemoryClient() {
  const api = useApiClient();
  const { accessToken } = useAuth();

  const [memories, setMemories] = useState<MemoryResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Filters
  const [searchQuery, setSearchQuery] = useState("");
  const [typeFilter, setTypeFilter] = useState<"all" | MemoryType>("all");
  const [showInactive, setShowInactive] = useState(true);

  // Create form
  const [newType, setNewType] = useState<MemoryType>("preference");
  const [newContent, setNewContent] = useState("");
  const [newImportance, setNewImportance] = useState(3);
  const [creating, setCreating] = useState(false);

  // Edit modal
  const [editTarget, setEditTarget] = useState<MemoryResponse | null>(null);
  const [editType, setEditType] = useState<MemoryType>("preference");
  const [editContent, setEditContent] = useState("");
  const [editImportance, setEditImportance] = useState(3);
  const [editActive, setEditActive] = useState(true);
  const [savingEdit, setSavingEdit] = useState(false);

  // Delete dialog
  const [deleteTarget, setDeleteTarget] = useState<MemoryResponse | null>(null);
  const [deleting, setDeleting] = useState(false);

  const loadMemories = useCallback(async () => {
    if (!accessToken) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.memories.list(false, 100, 0);
      setMemories(res.items);
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to load personal memories."
      );
    } finally {
      setLoading(false);
    }
  }, [api, accessToken]);

  useEffect(() => {
    if (!accessToken) return;
    let active = true;
    api.memories
      .list(false, 100, 0)
      .then((res) => {
        if (active) {
          setMemories(res.items);
          setError(null);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setError(
            err instanceof ApiClientError
              ? err.message
              : "Unable to load personal memories."
          );
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [api, accessToken]);

  const handleCreate = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    const cleaned = newContent.trim();
    if (!cleaned) {
      setError("Memory content cannot be empty.");
      return;
    }

    setCreating(true);
    try {
      const created = await api.memories.create({
        memory_type: newType,
        content: cleaned,
        importance: newImportance,
        is_active: true,
      });
      setMemories((prev) => [created, ...prev]);
      setNewContent("");
      setNotice("Personal memory saved.");
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to save personal memory."
      );
    } finally {
      setCreating(false);
    }
  };

  const openEdit = (mem: MemoryResponse) => {
    setEditTarget(mem);
    setEditType(mem.memory_type);
    setEditContent(mem.content);
    setEditImportance(mem.importance);
    setEditActive(mem.is_active);
  };

  const handleSaveEdit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!editTarget) return;
    const cleaned = editContent.trim();
    if (!cleaned) {
      setError("Memory content cannot be empty.");
      return;
    }

    setSavingEdit(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await api.memories.update(editTarget.id, {
        memory_type: editType,
        content: cleaned,
        importance: editImportance,
        is_active: editActive,
      });
      setMemories((prev) =>
        prev.map((m) => (m.id === updated.id ? updated : m))
      );
      setEditTarget(null);
      setNotice("Personal memory updated.");
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to update personal memory."
      );
    } finally {
      setSavingEdit(false);
    }
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    setError(null);
    setNotice(null);
    try {
      await api.memories.delete(deleteTarget.id);
      setMemories((prev) => prev.filter((m) => m.id !== deleteTarget.id));
      setDeleteTarget(null);
      setNotice("Personal memory deleted.");
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to delete personal memory."
      );
      setDeleteTarget(null);
    } finally {
      setDeleting(false);
    }
  };

  const filtered = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return memories.filter((m) => {
      if (!showInactive && !m.is_active) return false;
      if (typeFilter !== "all" && m.memory_type !== typeFilter) return false;
      if (!q) return true;
      return m.content.toLowerCase().includes(q);
    });
  }, [memories, searchQuery, typeFilter, showInactive]);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border-subtle)] pb-5">
        <div>
          <span className="inline-flex rounded-full bg-[var(--surface-blue)] px-3 py-1 text-xs font-medium text-[var(--text-primary)]">
            Cross-Chat Context
          </span>
          <h1 className="font-editorial mt-3 text-3xl font-medium tracking-tight text-[var(--text-primary)]">
            Personal Memory
          </h1>
          <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
            Manage persistent user preferences, goals, and constraints used when{" "}
            <code>Include Personal Memory</code> is enabled in chat.
          </p>
        </div>

        <button
          type="button"
          disabled={loading}
          onClick={() => void loadMemories()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)] disabled:opacity-60"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {/* Explicit Separation Notice */}
      <div className="flex items-start gap-2.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-blue)]/50 px-4 py-3 text-xs text-[var(--text-primary)]">
        <ShieldAlert
          className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent-primary)]"
          aria-hidden="true"
        />
        <p>
          <strong>Strict Evidence Separation:</strong> Personal memories guide assistant
          style and context across conversations, but are{" "}
          <strong>never</strong> treated as research sources or cited as academic evidence.
        </p>
      </div>

      {/* Add Memory Form */}
      <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-5 shadow-[var(--shadow-card)]">
        <h2 className="text-sm font-semibold text-[var(--text-primary)]">
          Add Personal Memory
        </h2>
        <form onSubmit={handleCreate} className="mt-3 space-y-3">
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label
                htmlFor="new-mem-type"
                className="mb-1 block text-xs font-medium text-[var(--text-secondary)]"
              >
                Memory Type
              </label>
              <select
                id="new-mem-type"
                value={newType}
                onChange={(e) => setNewType(e.target.value as MemoryType)}
                className="h-9 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 text-xs text-[var(--text-primary)] focus:border-[var(--accent-primary)] focus:outline-none"
              >
                {MEMORY_TYPES.map((t) => (
                  <option key={t} value={t}>
                    {MEMORY_TYPE_LABELS[t]}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="new-mem-importance"
                className="mb-1 block text-xs font-medium text-[var(--text-secondary)]"
              >
                Importance (1–5)
              </label>
              <select
                id="new-mem-importance"
                value={newImportance}
                onChange={(e) => setNewImportance(Number(e.target.value))}
                className="h-9 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 text-xs text-[var(--text-primary)] focus:border-[var(--accent-primary)] focus:outline-none"
              >
                {[1, 2, 3, 4, 5].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <label
              htmlFor="new-mem-content"
              className="mb-1 block text-xs font-medium text-[var(--text-secondary)]"
            >
              Memory Content
            </label>
            <textarea
              id="new-mem-content"
              rows={2}
              maxLength={1000}
              value={newContent}
              onChange={(e) => setNewContent(e.target.value)}
              placeholder="e.g., I prefer concise bullet-point technical summaries."
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:bg-[var(--bg-primary)] focus:outline-none"
            />
          </div>

          <button
            type="submit"
            disabled={creating}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent-primary)] px-4 py-2 text-xs font-medium text-white hover:bg-[var(--accent-primary-hover)] disabled:opacity-60"
          >
            {creating ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Plus className="h-3.5 w-3.5" />
            )}
            {creating ? "Saving..." : "Save Memory"}
          </button>
        </form>
      </section>

      {error && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-xl border border-red-200 bg-[var(--surface-pink)] px-4 py-3 text-xs text-red-900"
        >
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {notice && (
        <div
          role="status"
          className="flex items-center gap-2 rounded-xl bg-[var(--surface-sage)] px-4 py-3 text-xs font-medium text-[var(--accent-primary)]"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {/* Search & Filters */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="relative max-w-sm flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
          <input
            type="search"
            aria-label="Search memories"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search stored memories..."
            className="h-9 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] pl-9 pr-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Filter by memory type"
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value as "all" | MemoryType)}
            className="h-9 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] px-2.5 text-xs text-[var(--text-primary)]"
          >
            <option value="all">All types</option>
            {MEMORY_TYPES.map((t) => (
              <option key={t} value={t}>
                {MEMORY_TYPE_LABELS[t]}
              </option>
            ))}
          </select>

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-primary)] px-3 py-1.5 text-xs text-[var(--text-secondary)]">
            <input
              type="checkbox"
              checked={showInactive}
              onChange={(e) => setShowInactive(e.target.checked)}
              className="accent-[var(--accent-primary)]"
            />
            Show inactive
          </label>
        </div>
      </div>

      {/* Memories List */}
      {loading ? (
        <div className="space-y-3">
          {[0, 1, 2].map((i) => (
            <div
              key={i}
              className="h-24 animate-pulse rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)]"
            />
          ))}
        </div>
      ) : filtered.length === 0 ? (
        <div className="rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--bg-primary)] p-8 text-center">
          <Brain className="mx-auto h-7 w-7 text-[var(--text-muted)]" />
          <p className="mt-3 text-sm font-medium text-[var(--text-primary)]">
            {memories.length === 0
              ? "No personal memories stored yet"
              : "No memories match your filter"}
          </p>
          <p className="mt-1 text-xs text-[var(--text-secondary)]">
            Add a memory above or chat with Include Personal Memory enabled.
          </p>
        </div>
      ) : (
        <div className="grid gap-3 md:grid-cols-2">
          {filtered.map((mem) => (
            <article
              key={mem.id}
              className="flex flex-col justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-4 shadow-[var(--shadow-card)]"
            >
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <span className="rounded-full bg-[var(--surface-blue)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--text-primary)]">
                      {MEMORY_TYPE_LABELS[mem.memory_type]}
                    </span>
                    <span className="rounded-full bg-[var(--surface-sand)] px-2 py-0.5 text-[11px] text-[var(--text-secondary)]">
                      Importance {mem.importance}/5
                    </span>
                  </div>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                      mem.is_active
                        ? "bg-[var(--surface-sage)] text-[var(--accent-primary)]"
                        : "bg-[var(--surface-pink)] text-red-900"
                    }`}
                  >
                    {mem.is_active ? "Active" : "Inactive"}
                  </span>
                </div>
                <p className="mt-2.5 text-sm leading-relaxed text-[var(--text-primary)]">
                  {mem.content}
                </p>
              </div>

              <div className="mt-4 flex items-center justify-between border-t border-[var(--border-subtle)] pt-3 text-[11px] text-[var(--text-muted)]">
                <span>Updated {new Date(mem.updated_at).toLocaleDateString()}</span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => openEdit(mem)}
                    aria-label="Edit memory"
                    className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-1 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)]"
                  >
                    <Pencil className="h-3 w-3" />
                    Edit
                  </button>
                  <button
                    type="button"
                    onClick={() => setDeleteTarget(mem)}
                    aria-label="Delete memory"
                    className="rounded-md border border-[var(--border-subtle)] p-1 text-[var(--text-secondary)] hover:bg-[var(--surface-pink)] hover:text-red-900"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}

      {/* Edit Memory Modal */}
      {editTarget && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/30 p-4 backdrop-blur-[1px]"
          role="dialog"
          aria-modal="true"
          aria-labelledby="edit-mem-title"
        >
          <div className="w-full max-w-lg rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-6 shadow-[var(--shadow-elevated)]">
            <div className="flex items-center justify-between">
              <h2
                id="edit-mem-title"
                className="font-editorial text-lg font-medium text-[var(--text-primary)]"
              >
                Edit Personal Memory
              </h2>
              <button
                type="button"
                onClick={() => setEditTarget(null)}
                aria-label="Close edit dialog"
                className="rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--surface-sand)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <form onSubmit={handleSaveEdit} className="mt-4 space-y-3">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-xs font-medium text-[var(--text-secondary)]">
                    Type
                  </label>
                  <select
                    value={editType}
                    onChange={(e) => setEditType(e.target.value as MemoryType)}
                    className="h-9 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 text-xs"
                  >
                    {MEMORY_TYPES.map((t) => (
                      <option key={t} value={t}>
                        {MEMORY_TYPE_LABELS[t]}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-[var(--text-secondary)]">
                    Importance (1–5)
                  </label>
                  <select
                    value={editImportance}
                    onChange={(e) => setEditImportance(Number(e.target.value))}
                    className="h-9 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 text-xs"
                  >
                    {[1, 2, 3, 4, 5].map((n) => (
                      <option key={n} value={n}>
                        {n}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-[var(--text-secondary)]">
                  Content
                </label>
                <textarea
                  rows={3}
                  maxLength={1000}
                  value={editContent}
                  onChange={(e) => setEditContent(e.target.value)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3 text-xs"
                />
              </div>

              <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-[var(--text-primary)]">
                <input
                  type="checkbox"
                  checked={editActive}
                  onChange={(e) => setEditActive(e.target.checked)}
                  className="accent-[var(--accent-primary)]"
                />
                Active (eligible for cross-chat retrieval)
              </label>

              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  disabled={savingEdit}
                  onClick={() => setEditTarget(null)}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-4 py-2 text-xs font-medium"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={savingEdit}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent-primary)] px-4 py-2 text-xs font-medium text-white hover:bg-[var(--accent-primary-hover)] disabled:opacity-60"
                >
                  {savingEdit && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  Save Changes
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Delete Confirmation */}
      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete personal memory?"
        description="This permanently removes this memory from cross-chat retrieval."
        confirmLabel={deleting ? "Deleting..." : "Delete"}
        busy={deleting}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={() => void confirmDelete()}
      />
    </div>
  );
}
