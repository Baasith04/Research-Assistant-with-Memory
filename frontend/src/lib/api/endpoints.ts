import { apiDownload, apiRequest } from "@/lib/api/client";
import type {
  ComparisonAnalyzeRequest,
  ComparisonAnalyzeResponse,
  ComparisonRetrieveRequest,
  ComparisonRetrieveResponse,
  ConversationCreateRequest,
  ConversationDeleteResponse,
  ConversationDetailResponse,
  ConversationListResponse,
  ConversationResponse,
  ConversationUpdateRequest,
  HealthResponse,
  MemoryCreateRequest,
  MemoryDeleteResponse,
  MemoryListResponse,
  MemoryResponse,
  MemoryUpdateRequest,
  QuestionRequest,
  QuestionResponse,
  ReportCreateRequest,
  ReportDeleteResponse,
  ReportGenerateRequest,
  ReportGenerateResponse,
  ReportListResponse,
  ReportUpdateRequest,
  SavedReportResponse,
  SourceCreateRequest,
  SourceDeleteResponse,
  SourceDetailResponse,
  SourceIngestResponse,
  SourceListResponse,
} from "@/types/api";

export function createApiClient(
  accessToken: string | null,
  onUnauthorized?: () => void
) {
  const auth = { accessToken, onUnauthorized };

  return {
    health: () => apiRequest<HealthResponse>("/api/v1/health"),

    sources: {
      list: (limit = 50, offset = 0) =>
        apiRequest<SourceListResponse>(
          `/api/v1/sources?limit=${limit}&offset=${offset}`,
          auth
        ),
      get: (sourceId: string) =>
        apiRequest<SourceDetailResponse>(`/api/v1/sources/${sourceId}`, auth),
      create: (payload: SourceCreateRequest) =>
        apiRequest<SourceIngestResponse>("/api/v1/sources", {
          ...auth,
          method: "POST",
          body: payload,
        }),
      reprocess: (sourceId: string) =>
        apiRequest<SourceIngestResponse>(`/api/v1/sources/${sourceId}/reprocess`, {
          ...auth,
          method: "POST",
        }),
      delete: (sourceId: string) =>
        apiRequest<SourceDeleteResponse>(`/api/v1/sources/${sourceId}`, {
          ...auth,
          method: "DELETE",
        }),
    },

    chat: {
      ask: (payload: QuestionRequest, idempotencyKey?: string) =>
        apiRequest<QuestionResponse>("/api/v1/chat/ask", {
          ...auth,
          method: "POST",
          body: payload,
          idempotencyKey,
        }),
    },

    conversations: {
      list: (limit = 50, offset = 0) =>
        apiRequest<ConversationListResponse>(
          `/api/v1/conversations?limit=${limit}&offset=${offset}`,
          auth
        ),
      get: (conversationId: string) =>
        apiRequest<ConversationDetailResponse>(
          `/api/v1/conversations/${conversationId}`,
          auth
        ),
      create: (payload: ConversationCreateRequest = {}) =>
        apiRequest<ConversationResponse>("/api/v1/conversations", {
          ...auth,
          method: "POST",
          body: payload,
        }),
      rename: (conversationId: string, payload: ConversationUpdateRequest) =>
        apiRequest<ConversationResponse>(`/api/v1/conversations/${conversationId}`, {
          ...auth,
          method: "PATCH",
          body: payload,
        }),
      delete: (conversationId: string) =>
        apiRequest<ConversationDeleteResponse>(
          `/api/v1/conversations/${conversationId}`,
          {
            ...auth,
            method: "DELETE",
          }
        ),
    },

    memories: {
      list: (activeOnly = true, limit = 50, offset = 0) =>
        apiRequest<MemoryListResponse>(
          `/api/v1/memories?active_only=${activeOnly}&limit=${limit}&offset=${offset}`,
          auth
        ),
      create: (payload: MemoryCreateRequest) =>
        apiRequest<MemoryResponse>("/api/v1/memories", {
          ...auth,
          method: "POST",
          body: payload,
        }),
      update: (memoryId: string, payload: MemoryUpdateRequest) =>
        apiRequest<MemoryResponse>(`/api/v1/memories/${memoryId}`, {
          ...auth,
          method: "PATCH",
          body: payload,
        }),
      delete: (memoryId: string) =>
        apiRequest<MemoryDeleteResponse>(`/api/v1/memories/${memoryId}`, {
          ...auth,
          method: "DELETE",
        }),
    },

    comparisons: {
      retrieve: (payload: ComparisonRetrieveRequest) =>
        apiRequest<ComparisonRetrieveResponse>("/api/v1/comparisons/retrieve", {
          ...auth,
          method: "POST",
          body: payload,
        }),
      analyze: (payload: ComparisonAnalyzeRequest) =>
        apiRequest<ComparisonAnalyzeResponse>("/api/v1/comparisons/analyze", {
          ...auth,
          method: "POST",
          body: payload,
        }),
    },

    reports: {
      list: (limit = 50, offset = 0) =>
        apiRequest<ReportListResponse>(
          `/api/v1/reports?limit=${limit}&offset=${offset}`,
          auth
        ),
      get: (reportId: string) =>
        apiRequest<SavedReportResponse>(`/api/v1/reports/${reportId}`, auth),
      generate: (payload: ReportGenerateRequest) =>
        apiRequest<ReportGenerateResponse>("/api/v1/reports/generate", {
          ...auth,
          method: "POST",
          body: payload,
        }),
      createAndSave: (payload: ReportCreateRequest, idempotencyKey?: string) =>
        apiRequest<SavedReportResponse>("/api/v1/reports", {
          ...auth,
          method: "POST",
          body: payload,
          idempotencyKey,
        }),
      updateTitle: (reportId: string, payload: ReportUpdateRequest) =>
        apiRequest<SavedReportResponse>(`/api/v1/reports/${reportId}`, {
          ...auth,
          method: "PATCH",
          body: payload,
        }),
      delete: (reportId: string) =>
        apiRequest<ReportDeleteResponse>(`/api/v1/reports/${reportId}`, {
          ...auth,
          method: "DELETE",
        }),
      exportPdf: (reportId: string, fallbackFilename = "research-report.pdf") =>
        apiDownload(`/api/v1/reports/${reportId}/export/pdf`, {
          accessToken,
          fallbackFilename,
          onUnauthorized,
        }),
      exportMarkdown: (reportId: string, fallbackFilename = "research-report.md") =>
        apiDownload(`/api/v1/reports/${reportId}/export/markdown`, {
          accessToken,
          fallbackFilename,
          onUnauthorized,
        }),
    },
  };
}
