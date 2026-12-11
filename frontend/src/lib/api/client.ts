import type { ApiErrorPayload } from "@/types/api";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL?.trim() || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export class ApiClientError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly retryAfterSeconds: number | null;

  constructor(
    message: string,
    status: number,
    errorCode = "api_error",
    retryAfterSeconds: number | null = null
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.errorCode = errorCode;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

export interface RequestOptions {
  method?: "GET" | "POST" | "PATCH" | "DELETE";
  accessToken?: string | null;
  body?: unknown;
  idempotencyKey?: string;
  signal?: AbortSignal;
  onUnauthorized?: () => void;
}

export async function apiRequest<T>(
  path: string,
  options: RequestOptions = {}
): Promise<T> {
  const {
    method = "GET",
    accessToken,
    body,
    idempotencyKey,
    signal,
    onUnauthorized,
  } = options;

  const headers: Record<string, string> = {
    Accept: "application/json",
  };

  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  if (accessToken) {
    headers["Authorization"] = `Bearer ${accessToken}`;
  }
  if (idempotencyKey) {
    headers["Idempotency-Key"] = idempotencyKey;
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (err) {
    throw new ApiClientError(
      err instanceof Error && err.name === "AbortError"
        ? "Request was cancelled."
        : "Unable to reach the research backend. Confirm FastAPI is running.",
      0,
      "network_error"
    );
  }

  if (response.status === 401 && onUnauthorized) {
    onUnauthorized();
  }

  const rawText = await response.text();
  let parsed: unknown = null;
  if (rawText) {
    try {
      parsed = JSON.parse(rawText);
    } catch {
      parsed = null;
    }
  }

  if (!response.ok) {
    const errObj = (parsed && typeof parsed === "object" ? parsed : {}) as ApiErrorPayload;
    const retryAfterHeader = response.headers.get("Retry-After");
    const retryAfter = retryAfterHeader ? Number.parseInt(retryAfterHeader, 10) : null;
    const message =
      errObj.detail ||
      errObj.message ||
      `Request failed with status ${response.status}.`;
    throw new ApiClientError(
      message,
      response.status,
      errObj.error_code || "http_error",
      Number.isFinite(retryAfter) ? retryAfter : null
    );
  }

  return parsed as T;
}

function parseFilenameFromDisposition(
  headerValue: string | null,
  fallback: string
): string {
  if (!headerValue) return fallback;
  const match = /filename="?([^";\n]+)"?/i.exec(headerValue);
  return match?.[1]?.trim() || fallback;
}

export async function apiDownload(
  path: string,
  options: {
    accessToken?: string | null;
    fallbackFilename: string;
    onUnauthorized?: () => void;
  }
): Promise<string> {
  const headers: Record<string, string> = {};
  if (options.accessToken) {
    headers["Authorization"] = `Bearer ${options.accessToken}`;
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method: "GET",
      headers,
    });
  } catch {
    throw new ApiClientError(
      "Unable to reach the research backend for export.",
      0,
      "network_error"
    );
  }

  if (response.status === 401 && options.onUnauthorized) {
    options.onUnauthorized();
  }

  if (!response.ok) {
    let message = `Export failed with status ${response.status}.`;
    try {
      const errObj = (await response.json()) as ApiErrorPayload;
      message = errObj.detail || errObj.message || message;
    } catch {
      // Ignore non-JSON error body
    }
    throw new ApiClientError(message, response.status);
  }

  const blob = await response.blob();
  const filename = parseFilenameFromDisposition(
    response.headers.get("Content-Disposition"),
    options.fallbackFilename
  );

  const objectUrl = URL.createObjectURL(blob);
  try {
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  } finally {
    URL.revokeObjectURL(objectUrl);
  }

  return filename;
}
