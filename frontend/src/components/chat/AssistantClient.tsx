"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import { useRouter, useSearchParams } from "next/navigation";
import {
  AlertCircle,
  AlertTriangle,
  BookOpen,
  Brain,
  Check,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  History,
  Loader2,
  MessageSquare,
  Pencil,
  Plus,
  Search,
  Send,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { useAuth } from "@/components/auth/AuthProvider";
import { MarkdownContent } from "@/components/chat/MarkdownContent";
import { ConfirmDialog } from "@/components/ui/ConfirmDialog";
import { useApiClient } from "@/hooks/useApiClient";
import { ApiClientError } from "@/lib/api/client";
import type {
  CitationResponse,
  ConversationResponse,
  MemoryReferenceResponse,
  MessageRole,
  SourceResponse,
} from "@/types/api";

export interface ChatTurnView {
  id: string;
  role: MessageRole;
  content: string;
  citations: CitationResponse[];
  createdAt: string;
  insufficientContext?: boolean;
  retrievedChunks?: number;
  memoriesUsed?: number;
  memoryReferences?: MemoryReferenceResponse[];
  memoriesExtracted?: number;
}

export function getInsufficientContextMessage(
  insufficientContext?: boolean,
  retrievedChunks?: number
): string | null {
  if (insufficientContext !== true) {
    return null;
  }
  if (retrievedChunks === 0) {
    return "No ingested source chunks met the similarity threshold for this question.";
  }
  if (typeof retrievedChunks === "number" && retrievedChunks > 0) {
    return "Retrieved sources did not contain sufficient evidence to fully answer this question.";
  }
  return "Insufficient source evidence to fully answer this question.";
}

export function AssistantClient() {
  const api = useApiClient();
  const { accessToken } = useAuth();
  const router = useRouter();
  const searchParams = useSearchParams();
  const urlConversationId = searchParams.get("conversation");

  // Conversations sidebar state
  const [conversations, setConversations] = useState<ConversationResponse[]>([]);
  const [convsLoading, setConvsLoading] = useState(true);
  const [convsError, setConvsError] = useState<string | null>(null);
  const [convSearch, setConvSearch] = useState("");
  const [mobileHistoryOpen, setMobileHistoryOpen] = useState(false);

  // Active conversation & messages
  const [activeConvId, setActiveConvId] = useState<string | null>(urlConversationId);
  const [activeTitle, setActiveTitle] = useState<string>("New Research Conversation");
  const [messages, setMessages] = useState<ChatTurnView[]>([]);
  const [messagesLoading, setMessagesLoading] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);

  // Rename / Delete conversation state
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<ConversationResponse | null>(null);
  const [deletingConv, setDeletingConv] = useState(false);

  // Source scope & memory toggle
  const [sources, setSources] = useState<SourceResponse[]>([]);
  const [selectedSourceIds, setSelectedSourceIds] = useState<string[]>([]);
  const [sourcePickerOpen, setSourcePickerOpen] = useState(false);
  const [includeMemory, setIncludeMemory] = useState(true);

  // Composer & citation inspection
  const [question, setQuestion] = useState("");
  const [sending, setSending] = useState(false);
  const [expandedCitationKey, setExpandedCitationKey] = useState<string | null>(null);

  const loadConversations = useCallback(async () => {
    if (!accessToken) return;
    setConvsLoading(true);
    setConvsError(null);
    try {
      const res = await api.conversations.list(100, 0);
      setConversations(res.items);
    } catch (err) {
      setConvsError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to load conversations."
      );
    } finally {
      setConvsLoading(false);
    }
  }, [api, accessToken]);

  const openConversation = useCallback(
    async (convId: string, syncUrl = true) => {
      setActiveConvId(convId);
      setMessagesLoading(true);
      setChatError(null);
      setMobileHistoryOpen(false);
      if (syncUrl) {
        router.replace(`/assistant?conversation=${convId}`);
      }
      try {
        const detail = await api.conversations.get(convId);
        setActiveTitle(detail.title);
        setMessages(
          detail.messages.map((m) => ({
            id: m.id,
            role: m.role,
            content: m.content,
            citations: m.citations ?? [],
            createdAt: m.created_at,
          }))
        );
      } catch (err) {
        setChatError(
          err instanceof ApiClientError
            ? err.message
            : "Unable to load conversation messages."
        );
      } finally {
        setMessagesLoading(false);
      }
    },
    [api, router]
  );

  // Initial load of conversations + completed sources
  useEffect(() => {
    if (!accessToken) return;
    let active = true;

    Promise.all([
      api.conversations.list(100, 0),
      api.sources.list(100, 0),
    ])
      .then(([convRes, srcRes]) => {
        if (!active) return;
        setConversations(convRes.items);
        setSources(srcRes.items.filter((s) => s.status === "completed"));
        setConvsError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setConvsError(
          err instanceof ApiClientError
            ? err.message
            : "Unable to load workspace history."
        );
      })
      .finally(() => {
        if (active) setConvsLoading(false);
      });

    return () => {
      active = false;
    };
  }, [api, accessToken]);

  // Load conversation from URL query param on initial mount / param change
  useEffect(() => {
    if (!accessToken || !urlConversationId) return;
    let active = true;
    api.conversations
      .get(urlConversationId)
      .then((detail) => {
        if (!active) return;
        setActiveConvId(urlConversationId);
        setActiveTitle(detail.title);
        setMessages(
          detail.messages.map((m) => ({
            id: m.id,
            role: m.role,
            content: m.content,
            citations: m.citations ?? [],
            createdAt: m.created_at,
          }))
        );
        setChatError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setChatError(
          err instanceof ApiClientError
            ? err.message
            : "Unable to load conversation messages."
        );
      })
      .finally(() => {
        if (active) setMessagesLoading(false);
      });
    return () => {
      active = false;
    };
  }, [accessToken, urlConversationId, api]);

  const handleNewConversation = async () => {
    setChatError(null);
    try {
      const created = await api.conversations.create({ title: "New Conversation" });
      setConversations((prev) => [created, ...prev]);
      setActiveConvId(created.id);
      setActiveTitle(created.title);
      setMessages([]);
      setMobileHistoryOpen(false);
      router.replace(`/assistant?conversation=${created.id}`);
    } catch (err) {
      setChatError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to create a new conversation."
      );
    }
  };

  const handleRenameSubmit = async (convId: string) => {
    const trimmed = renameValue.trim();
    if (!trimmed) return;
    try {
      const updated = await api.conversations.rename(convId, { title: trimmed });
      setConversations((prev) =>
        prev.map((c) => (c.id === convId ? updated : c))
      );
      if (activeConvId === convId) {
        setActiveTitle(updated.title);
      }
      setRenamingId(null);
    } catch (err) {
      setChatError(
        err instanceof ApiClientError ? err.message : "Failed to rename conversation."
      );
    }
  };

  const confirmDeleteConversation = async () => {
    if (!deleteTarget) return;
    setDeletingConv(true);
    try {
      await api.conversations.delete(deleteTarget.id);
      setConversations((prev) => prev.filter((c) => c.id !== deleteTarget.id));
      if (activeConvId === deleteTarget.id) {
        setActiveConvId(null);
        setActiveTitle("New Research Conversation");
        setMessages([]);
        router.replace("/assistant");
      }
      setDeleteTarget(null);
    } catch (err) {
      setChatError(
        err instanceof ApiClientError ? err.message : "Failed to delete conversation."
      );
      setDeleteTarget(null);
    } finally {
      setDeletingConv(false);
    }
  };

  const sendQuestion = async () => {
    const trimmed = question.trim();
    if (!trimmed || sending) return;

    setSending(true);
    setChatError(null);

    try {
      let convId = activeConvId;
      if (!convId) {
        const autoTitle =
          trimmed.length > 60 ? `${trimmed.slice(0, 57)}...` : trimmed;
        const created = await api.conversations.create({ title: autoTitle });
        convId = created.id;
        setConversations((prev) => [created, ...prev]);
        setActiveConvId(convId);
        setActiveTitle(created.title);
        router.replace(`/assistant?conversation=${convId}`);
      }

      const optimisticUserTurn: ChatTurnView = {
        id: `temp-user-${Date.now()}`,
        role: "user",
        content: trimmed,
        citations: [],
        createdAt: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, optimisticUserTurn]);
      setQuestion("");

      const idempotencyKey =
        typeof crypto !== "undefined" && "randomUUID" in crypto
          ? crypto.randomUUID()
          : `chat-${Date.now()}-${Math.random().toString(36).slice(2)}`;

      const res = await api.chat.ask(
        {
          question: trimmed,
          source_ids: selectedSourceIds,
          conversation_id: convId,
          include_memory: includeMemory,
        },
        idempotencyKey
      );

      const assistantTurn: ChatTurnView = {
        id: res.message_id || `assistant-${Date.now()}`,
        role: "assistant",
        content: res.answer,
        citations: res.citations,
        createdAt: new Date().toISOString(),
        insufficientContext: res.insufficient_context,
        retrievedChunks: res.retrieved_chunks,
        memoriesUsed: res.memories_used,
        memoryReferences: res.memory_references,
        memoriesExtracted: res.memories_extracted,
      };
      setMessages((prev) => [...prev, assistantTurn]);
    } catch (err) {
      setChatError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to generate a response from the research backend."
      );
    } finally {
      setSending(false);
    }
  };

  const handleComposerSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    void sendQuestion();
  };

  const handleComposerKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void sendQuestion();
    }
  };

  const toggleSourceSelection = (sourceId: string) => {
    setSelectedSourceIds((prev) =>
      prev.includes(sourceId)
        ? prev.filter((id) => id !== sourceId)
        : [...prev, sourceId]
    );
  };

  const filteredConversations = useMemo(() => {
    const q = convSearch.trim().toLowerCase();
    if (!q) return conversations;
    return conversations.filter((c) => c.title.toLowerCase().includes(q));
  }, [conversations, convSearch]);

  const conversationListPanel = (
    <div className="flex h-full flex-col bg-[var(--bg-primary)]">
      <div className="border-b border-[var(--border-subtle)] p-3">
        <button
          type="button"
          onClick={() => void handleNewConversation()}
          className="inline-flex h-9 w-full items-center justify-center gap-2 rounded-lg bg-[var(--accent-primary)] px-3 text-xs font-medium text-white transition-colors hover:bg-[var(--accent-primary-hover)]"
        >
          <Plus className="h-3.5 w-3.5" aria-hidden="true" />
          New Conversation
        </button>

        <div className="relative mt-2.5">
          <Search
            className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]"
            aria-hidden="true"
          />
          <input
            type="search"
            aria-label="Search conversations"
            value={convSearch}
            onChange={(e) => setConvSearch(e.target.value)}
            placeholder="Filter conversations..."
            className="h-8 w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] pl-8 pr-2.5 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:outline-none"
          />
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-2">
        {convsLoading ? (
          <div className="space-y-2 p-1">
            {[0, 1, 2, 3].map((i) => (
              <div
                key={i}
                className="h-11 animate-pulse rounded-lg bg-[var(--surface-sand)]"
              />
            ))}
          </div>
        ) : convsError ? (
          <div className="p-3 text-center text-xs text-red-900">
            <p>{convsError}</p>
            <button
              type="button"
              onClick={() => void loadConversations()}
              className="mt-2 rounded border border-red-200 px-2.5 py-1 text-[11px] font-medium hover:bg-[var(--surface-pink)]"
            >
              Retry
            </button>
          </div>
        ) : filteredConversations.length === 0 ? (
          <p className="p-4 text-center text-xs text-[var(--text-secondary)]">
            {conversations.length === 0
              ? "No saved conversations yet."
              : "No matching conversations."}
          </p>
        ) : (
          <ul className="space-y-1">
            {filteredConversations.map((conv) => {
              const isSelected = activeConvId === conv.id;
              const isRenaming = renamingId === conv.id;
              return (
                <li
                  key={conv.id}
                  className={`group rounded-lg transition-colors ${
                    isSelected
                      ? "bg-[var(--surface-sage)]"
                      : "hover:bg-[var(--bg-secondary)]"
                  }`}
                >
                  {isRenaming ? (
                    <div className="flex items-center gap-1 p-1.5">
                      <input
                        type="text"
                        value={renameValue}
                        onChange={(e) => setRenameValue(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") void handleRenameSubmit(conv.id);
                          if (e.key === "Escape") setRenamingId(null);
                        }}
                        aria-label="Rename conversation"
                        className="h-7 flex-1 rounded border border-[var(--border-strong)] bg-white px-2 text-xs text-[var(--text-primary)] focus:outline-none"
                        autoFocus
                      />
                      <button
                        type="button"
                        onClick={() => void handleRenameSubmit(conv.id)}
                        aria-label="Save title"
                        className="rounded p-1 text-[var(--accent-primary)] hover:bg-white"
                      >
                        <Check className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => setRenamingId(null)}
                        aria-label="Cancel rename"
                        className="rounded p-1 text-[var(--text-secondary)] hover:bg-white"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-center justify-between gap-1 px-2.5 py-2">
                      <button
                        type="button"
                        onClick={() => void openConversation(conv.id)}
                        className="min-w-0 flex-1 text-left"
                      >
                        <p
                          className={`truncate text-xs font-medium ${
                            isSelected
                              ? "text-[var(--accent-primary)]"
                              : "text-[var(--text-primary)]"
                          }`}
                        >
                          {conv.title}
                        </p>
                        <p className="mt-0.5 text-[10px] text-[var(--text-muted)]">
                          {new Date(conv.updated_at).toLocaleDateString()}
                        </p>
                      </button>
                      <div className="flex shrink-0 items-center gap-0.5 opacity-100 sm:opacity-0 sm:group-hover:opacity-100">
                        <button
                          type="button"
                          onClick={() => {
                            setRenamingId(conv.id);
                            setRenameValue(conv.title);
                          }}
                          aria-label={`Rename ${conv.title}`}
                          className="rounded p-1 text-[var(--text-secondary)] hover:bg-white hover:text-[var(--text-primary)]"
                        >
                          <Pencil className="h-3 w-3" />
                        </button>
                        <button
                          type="button"
                          onClick={() => setDeleteTarget(conv)}
                          aria-label={`Delete ${conv.title}`}
                          className="rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--surface-pink)] hover:text-red-900"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );

  return (
    <div className="flex h-[calc(100vh-7.5rem)] min-h-[540px] flex-col overflow-hidden rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] shadow-[var(--shadow-card)] lg:flex-row">
      {/* Desktop Conversation Sidebar */}
      <aside className="hidden w-72 shrink-0 border-r border-[var(--border-subtle)] lg:block">
        {conversationListPanel}
      </aside>

      {/* Mobile Conversation Drawer */}
      {mobileHistoryOpen && (
        <div
          className="fixed inset-0 z-50 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Conversation history"
        >
          <div
            className="fixed inset-0 bg-black/25"
            onClick={() => setMobileHistoryOpen(false)}
          />
          <div className="relative z-10 h-full w-72 max-w-[85vw] border-r border-[var(--border-subtle)] bg-[var(--bg-primary)] shadow-lg">
            {conversationListPanel}
          </div>
        </div>
      )}

      {/* Main Research Chat Panel */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Chat Top Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] bg-[var(--bg-primary)] px-4 py-3 sm:px-6">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              type="button"
              onClick={() => setMobileHistoryOpen(true)}
              aria-label="Open conversation history"
              className="inline-flex rounded-lg border border-[var(--border-subtle)] p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-secondary)] lg:hidden"
            >
              <History className="h-4 w-4" />
            </button>
            <div className="min-w-0">
              <h1 className="font-editorial truncate text-lg font-medium text-[var(--text-primary)]">
                {activeTitle}
              </h1>
              <p className="text-[11px] text-[var(--text-secondary)]">
                {selectedSourceIds.length === 0
                  ? `Searching all ${sources.length} completed source(s)`
                  : `Scoped to ${selectedSourceIds.length} selected source(s)`}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Source Scope Selector */}
            <div className="relative">
              <button
                type="button"
                aria-expanded={sourcePickerOpen}
                onClick={() => setSourcePickerOpen((prev) => !prev)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-sand)]"
              >
                <BookOpen className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true" />
                Sources ({selectedSourceIds.length === 0 ? "All" : selectedSourceIds.length})
                {sourcePickerOpen ? (
                  <ChevronUp className="h-3.5 w-3.5" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" />
                )}
              </button>

              {sourcePickerOpen && (
                <div className="absolute right-0 z-20 mt-1.5 w-72 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] p-3 shadow-[var(--shadow-elevated)]">
                  <div className="flex items-center justify-between pb-2">
                    <span className="text-xs font-semibold text-[var(--text-primary)]">
                      Filter by Sources
                    </span>
                    {selectedSourceIds.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setSelectedSourceIds([])}
                        className="text-[11px] font-medium text-[var(--accent-primary)] hover:underline"
                      >
                        Use all
                      </button>
                    )}
                  </div>
                  {sources.length === 0 ? (
                    <p className="py-2 text-xs text-[var(--text-secondary)]">
                      No completed sources in your Literature Vault.
                    </p>
                  ) : (
                    <ul className="max-h-52 space-y-1 overflow-y-auto">
                      {sources.map((src) => {
                        const checked = selectedSourceIds.includes(src.id);
                        return (
                          <li key={src.id}>
                            <label className="flex cursor-pointer items-start gap-2 rounded-md p-1.5 text-xs hover:bg-[var(--bg-secondary)]">
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={() => toggleSourceSelection(src.id)}
                                className="mt-0.5 accent-[var(--accent-primary)]"
                              />
                              <span className="line-clamp-2 text-[var(--text-primary)]">
                                {src.title || src.url}
                              </span>
                            </label>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Message History Area */}
        <div className="flex-1 overflow-y-auto bg-[var(--bg-secondary)]/50 px-4 py-5 sm:px-6">
          {messagesLoading ? (
            <div className="flex h-full items-center justify-center">
              <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
                <Loader2 className="h-4 w-4 animate-spin text-[var(--accent-primary)]" />
                Loading conversation history...
              </div>
            </div>
          ) : messages.length === 0 ? (
            <div className="mx-auto flex h-full max-w-xl flex-col items-center justify-center text-center">
              <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-[var(--surface-sage)] text-[var(--accent-primary)]">
                <Sparkles className="h-5 w-5" aria-hidden="true" />
              </span>
              <h2 className="font-editorial mt-4 text-xl font-medium text-[var(--text-primary)]">
                Evidence-Grounded AI Research Assistant
              </h2>
              <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-secondary)]">
                Ask questions across your ingested Literature Vault sources. Answers are
                grounded in retrieved chunks with verifiable citations, and personal memory
                is kept strictly separate from source evidence.
              </p>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-5">
              {messages.map((msg) => {
                const isUser = msg.role === "user";
                return (
                  <div
                    key={msg.id}
                    className={`flex ${isUser ? "justify-end" : "justify-start"}`}
                  >
                    <article
                      className={`w-full rounded-2xl p-4 shadow-[var(--shadow-card)] ${
                        isUser
                          ? "max-w-[82%] bg-[var(--surface-sage)] text-[var(--text-primary)]"
                          : "border border-[var(--border-subtle)] bg-[var(--bg-primary)]"
                      }`}
                    >
                      <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px] font-medium text-[var(--text-secondary)]">
                        <span className="flex items-center gap-1.5">
                          {isUser ? (
                            <MessageSquare className="h-3 w-3" aria-hidden="true" />
                          ) : (
                            <Sparkles
                              className="h-3 w-3 text-[var(--accent-primary)]"
                              aria-hidden="true"
                            />
                          )}
                          {isUser ? "You" : "Research Assistant"}
                        </span>
                        <span>{new Date(msg.createdAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
                      </div>

                      {isUser ? (
                        <p className="whitespace-pre-wrap text-sm leading-relaxed text-[var(--text-primary)]">
                          {msg.content}
                        </p>
                      ) : (
                        <div className="space-y-3">
                          {(() => {
                            const insufficientMsg = getInsufficientContextMessage(
                              msg.insufficientContext,
                              msg.retrievedChunks
                            );
                            if (!insufficientMsg) return null;
                            return (
                              <div
                                role="status"
                                className="flex items-start gap-2 rounded-lg border border-amber-200 bg-[#fef6e7] px-3 py-2 text-xs text-amber-950"
                              >
                                <AlertTriangle
                                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700"
                                  aria-hidden="true"
                                />
                                <span>{insufficientMsg}</span>
                              </div>
                            );
                          })()}

                          <MarkdownContent content={msg.content} />

                          {/* Research Citations */}
                          {msg.citations.length > 0 && (
                            <div className="border-t border-[var(--border-subtle)] pt-3">
                              <p className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                                Research Citations ({msg.citations.length})
                              </p>
                              <div className="mt-2 space-y-2">
                                {msg.citations.map((cit, idx) => {
                                  const key = `${msg.id}-${cit.chunk_id}-${idx}`;
                                  const expanded = expandedCitationKey === key;
                                  return (
                                    <div
                                      key={key}
                                      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-2.5 text-xs"
                                    >
                                      <div className="flex flex-wrap items-center justify-between gap-2">
                                        <button
                                          type="button"
                                          onClick={() =>
                                            setExpandedCitationKey(expanded ? null : key)
                                          }
                                          className="flex min-w-0 items-center gap-2 text-left font-medium text-[var(--text-primary)] hover:text-[var(--accent-primary)]"
                                        >
                                          <span className="inline-flex h-5 min-w-5 items-center justify-center rounded bg-[var(--surface-sage)] px-1.5 text-[11px] font-semibold text-[var(--accent-primary)]">
                                            [{idx + 1}]
                                          </span>
                                          <span className="truncate">
                                            {cit.source_title || cit.source_url}
                                          </span>
                                        </button>

                                        <div className="flex items-center gap-2 text-[11px] text-[var(--text-muted)]">
                                          <span>
                                            {(cit.similarity * 100).toFixed(0)}% match
                                          </span>
                                          <a
                                            href={cit.source_url}
                                            target="_blank"
                                            rel="noreferrer"
                                            aria-label={`Open source ${cit.source_title || cit.source_url}`}
                                            className="text-[var(--accent-primary)] hover:underline"
                                          >
                                            <ExternalLink className="h-3 w-3" />
                                          </a>
                                        </div>
                                      </div>

                                      <p
                                        className={`mt-1.5 text-[11px] leading-relaxed text-[var(--text-secondary)] ${
                                          expanded ? "" : "line-clamp-2"
                                        }`}
                                      >
                                        &ldquo;{cit.excerpt}&rdquo;
                                      </p>
                                    </div>
                                  );
                                })}
                              </div>
                            </div>
                          )}

                          {/* Personal Memory Context (strictly separate from Research Citations) */}
                          {(msg.memoriesUsed ?? 0) > 0 && (
                            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-blue)]/60 px-3 py-2 text-[11px] text-[var(--text-primary)]">
                              <div className="flex items-center gap-1.5 font-medium">
                                <Brain className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true" />
                                Personal Memory Context Applied ({msg.memoriesUsed}) — not a
                                research citation
                              </div>
                              {msg.memoryReferences && msg.memoryReferences.length > 0 && (
                                <div className="mt-1 flex flex-wrap gap-1.5">
                                  {msg.memoryReferences.map((mem) => (
                                    <span
                                      key={mem.memory_id}
                                      className="rounded bg-white/80 px-2 py-0.5 text-[10px] text-[var(--text-secondary)]"
                                    >
                                      {mem.memory_type} ({(mem.similarity * 100).toFixed(0)}%)
                                    </span>
                                  ))}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </article>
                  </div>
                );
              })}

              {sending && (
                <div className="flex justify-start">
                  <div className="flex items-center gap-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-primary)] px-4 py-3 text-xs text-[var(--text-secondary)] shadow-[var(--shadow-card)]">
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--accent-primary)]" />
                    Retrieving chunks and synthesizing grounded response...
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Error Banner */}
        {chatError && (
          <div
            role="alert"
            className="mx-4 mt-2 flex items-center justify-between gap-2 rounded-lg border border-red-200 bg-[var(--surface-pink)] px-3 py-2 text-xs text-red-900 sm:mx-6"
          >
            <div className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{chatError}</span>
            </div>
            <button
              type="button"
              onClick={() => setChatError(null)}
              aria-label="Dismiss error"
              className="rounded p-0.5 hover:bg-white/60"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Composer + Personal Memory Toggle */}
        <form
          onSubmit={handleComposerSubmit}
          className="border-t border-[var(--border-subtle)] bg-[var(--bg-primary)] px-4 py-3 sm:px-6"
        >
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              role="switch"
              aria-checked={includeMemory}
              onClick={() => setIncludeMemory((prev) => !prev)}
              className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                includeMemory
                  ? "border-[var(--accent-primary)] bg-[var(--surface-sage)] text-[var(--accent-primary)]"
                  : "border-[var(--border-subtle)] bg-[var(--bg-secondary)] text-[var(--text-secondary)]"
              }`}
            >
              <Brain className="h-3.5 w-3.5" aria-hidden="true" />
              Include Personal Memory: {includeMemory ? "ON" : "OFF"}
            </button>
            <span className="text-[11px] text-[var(--text-muted)]">
              Enter to send • Shift + Enter for new line
            </span>
          </div>

          <div className="flex items-end gap-2">
            <label htmlFor="research-composer" className="sr-only">
              Ask a research question
            </label>
            <textarea
              id="research-composer"
              rows={2}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={handleComposerKeyDown}
              disabled={sending}
              placeholder="Ask a question grounded in your Literature Vault sources..."
              className="max-h-36 min-h-[44px] flex-1 resize-y rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3.5 py-2.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:bg-[var(--bg-primary)] focus:outline-none disabled:opacity-60"
            />
            <button
              type="submit"
              disabled={sending || !question.trim()}
              aria-label="Send question"
              className="inline-flex h-11 shrink-0 items-center justify-center gap-1.5 rounded-xl bg-[var(--accent-primary)] px-4 text-xs font-medium text-white transition-colors hover:bg-[var(--accent-primary-hover)] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {sending ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              ) : (
                <Send className="h-4 w-4" aria-hidden="true" />
              )}
              <span className="hidden sm:inline">Send</span>
            </button>
          </div>
        </form>
      </div>

      {/* Delete Conversation Confirmation */}
      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete conversation?"
        description={`This will permanently delete "${deleteTarget?.title || ""}" and its message history.`}
        confirmLabel={deletingConv ? "Deleting..." : "Delete"}
        busy={deletingConv}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={() => void confirmDeleteConversation()}
      />
    </div>
  );
}
