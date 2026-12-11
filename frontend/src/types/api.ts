/**
 * Exact TypeScript contracts matching FastAPI Pydantic schemas in backend/app/schemas/.
 */

export type SourceStatus = "pending" | "processing" | "completed" | "failed";
export type MessageRole = "user" | "assistant" | "system";
export type MemoryType =
  | "preference"
  | "profile_fact"
  | "research_goal"
  | "constraint"
  | "domain_context";
export type ContradictionClassification =
  | "direct_contradiction"
  | "contextual_difference";

export interface ApiErrorPayload {
  detail?: string;
  message?: string;
  error_code?: string;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  environment: string;
  timestamp: string;
}

// --- Sources (/api/v1/sources) ---

export interface SourceCreateRequest {
  url: string;
}

export interface SourceResponse {
  id: string;
  url: string;
  title: string | null;
  domain: string | null;
  content_hash: string | null;
  status: SourceStatus;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface SourceDetailResponse extends SourceResponse {
  chunk_count: number;
}

export interface SourceIngestResponse {
  source: SourceResponse;
  chunks_created: number;
  unchanged: boolean;
}

export interface SourceListResponse {
  items: SourceResponse[];
  limit: number;
  offset: number;
}

export interface SourceDeleteResponse {
  deleted: boolean;
  source_id: string;
}

// --- Chat & Conversations (/api/v1/chat, /api/v1/conversations) ---

export interface QuestionRequest {
  question: string;
  source_ids?: string[];
  conversation_id?: string | null;
  include_memory?: boolean;
}

export interface CitationResponse {
  chunk_id: string;
  source_id: string;
  source_title: string | null;
  source_url: string;
  similarity: number;
  excerpt: string;
}

export interface MemoryReferenceResponse {
  memory_id: string;
  memory_type: MemoryType;
  similarity: number;
}

export interface QuestionResponse {
  answer: string;
  citations: CitationResponse[];
  insufficient_context: boolean;
  retrieved_chunks: number;
  conversation_id: string | null;
  message_id: string | null;
  memories_extracted: number;
  memories_used: number;
  memory_references: MemoryReferenceResponse[];
}

export interface ConversationCreateRequest {
  title?: string;
}

export interface ConversationUpdateRequest {
  title: string;
}

export interface ConversationResponse {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  items: ConversationResponse[];
  limit: number;
  offset: number;
}

export interface MessageResponse {
  id: string;
  conversation_id: string;
  role: MessageRole;
  content: string;
  citations: CitationResponse[];
  created_at: string;
}

export interface ConversationDetailResponse extends ConversationResponse {
  messages: MessageResponse[];
}

export interface ConversationDeleteResponse {
  deleted: boolean;
  conversation_id: string;
}

// --- Personal Memory (/api/v1/memories) ---

export interface MemoryCreateRequest {
  memory_type: MemoryType;
  content: string;
  importance?: number;
  source_conversation_id?: string | null;
  is_active?: boolean;
}

export interface MemoryUpdateRequest {
  memory_type?: MemoryType;
  content?: string;
  importance?: number;
  is_active?: boolean;
}

export interface MemoryResponse {
  id: string;
  memory_type: MemoryType;
  content: string;
  importance: number;
  source_conversation_id: string | null;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface MemoryListResponse {
  items: MemoryResponse[];
  limit: number;
  offset: number;
}

export interface MemoryDeleteResponse {
  deleted: boolean;
  memory_id: string;
}

// --- Comparisons (/api/v1/comparisons) ---

export interface ComparisonRetrieveRequest {
  topic: string;
  source_ids: string[];
  max_chunks_per_source?: number;
  match_threshold?: number | null;
}

export interface ComparisonSourceMetadata {
  source_id: string;
  title: string | null;
  url: string;
  domain: string | null;
  status: SourceStatus;
}

export interface ComparisonChunkItem {
  chunk_id: string;
  source_id: string;
  source_title: string | null;
  source_url: string;
  chunk_index: number;
  similarity: number;
  excerpt: string;
}

export interface ComparisonSourceGroup {
  source_id: string;
  source_title: string | null;
  source_url: string;
  chunk_count: number;
  chunks: ComparisonChunkItem[];
}

export interface ComparisonRetrieveResponse {
  topic: string;
  selected_sources: ComparisonSourceMetadata[];
  chunk_groups: ComparisonSourceGroup[];
  total_chunks: number;
  sources_without_results: string[];
}

export type ComparisonAnalyzeRequest = ComparisonRetrieveRequest;

export interface AgreementFinding {
  claim: string;
  summary: string;
  supporting_references: ComparisonChunkItem[];
}

export interface ContradictionFinding {
  topic: string;
  classification: ContradictionClassification;
  summary: string;
  distinction_reason: string;
  side_a_position: string;
  side_a_references: ComparisonChunkItem[];
  side_b_position: string;
  side_b_references: ComparisonChunkItem[];
}

export interface ResearchGapFinding {
  gap: string;
  reason: string;
  related_references: ComparisonChunkItem[];
}

export interface ComparisonAnalyzeResponse {
  topic: string;
  selected_sources: ComparisonSourceMetadata[];
  sources_without_results: string[];
  retrieved_chunks: number;
  insufficient_evidence: boolean;
  insufficient_evidence_reason: string | null;
  agreements: AgreementFinding[];
  contradictions: ContradictionFinding[];
  contextual_differences: ContradictionFinding[];
  research_gaps: ResearchGapFinding[];
}

// --- Reports (/api/v1/reports) ---

export type ReportGenerateRequest = ComparisonAnalyzeRequest;

export interface ReferencedFinding {
  statement: string;
  references: ComparisonChunkItem[];
}

export interface SourceFindingsSection {
  source_id: string;
  source_title: string | null;
  source_url: string;
  summary: string;
  key_findings: ReferencedFinding[];
}

export interface StructuredResearchReport {
  title: string;
  topic_and_objective: string;
  executive_summary: string;
  introduction_and_background: string;
  individual_source_findings: SourceFindingsSection[];
  areas_of_agreement: AgreementFinding[];
  direct_contradictions: ContradictionFinding[];
  contextual_differences: ContradictionFinding[];
  research_gaps: ResearchGapFinding[];
  overall_analysis: string;
  conclusion: string;
  references: ComparisonChunkItem[];
}

export interface ReportGenerateResponse {
  report: StructuredResearchReport;
  insufficient_evidence: boolean;
  insufficient_evidence_reason: string | null;
  selected_sources: ComparisonSourceMetadata[];
  sources_without_results: string[];
  retrieved_chunks: number;
}

export interface ReportCreateRequest extends ReportGenerateRequest {
  title?: string | null;
  conversation_id?: string | null;
}

export interface ReportUpdateRequest {
  title: string;
}

export interface SavedReportResponse {
  saved: boolean;
  id: string | null;
  user_id: string | null;
  conversation_id: string | null;
  title: string;
  report: StructuredResearchReport;
  source_references: ComparisonChunkItem[];
  pdf_storage_path: string | null;
  created_at: string | null;
  insufficient_evidence: boolean;
  insufficient_evidence_reason: string | null;
}

export interface ReportSummaryResponse {
  id: string;
  user_id: string;
  conversation_id: string | null;
  title: string;
  reference_count: number;
  pdf_storage_path: string | null;
  created_at: string;
}

export interface ReportListResponse {
  items: ReportSummaryResponse[];
  limit: number;
  offset: number;
}

export interface ReportDeleteResponse {
  deleted: boolean;
  report_id: string;
}
