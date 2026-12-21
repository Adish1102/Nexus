// Task 7.8: one typed gateway to the NEXUS API — same-origin paths (Vite
// dev proxy in dev, FastAPI mount in production), bearer token attached
// when present, error bodies surfaced as ApiError with the server's detail.

import { getToken } from "../auth/token";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

interface RequestOptions {
  method?: "GET" | "POST";
  body?: unknown;
}

async function send(path: string, options: RequestOptions): Promise<Response> {
  const headers: Record<string, string> = { Accept: "application/json" };
  const token = getToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  return fetch(path, {
    method: options.method ?? "GET",
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
  });
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const response = await send(path, options);
  if (!response.ok) {
    let detail = `request failed with status ${response.status}`;
    try {
      const body: unknown = await response.json();
      if (
        typeof body === "object" &&
        body !== null &&
        "detail" in body &&
        typeof (body as { detail: unknown }).detail === "string"
      ) {
        detail = (body as { detail: string }).detail;
      }
    } catch {
      // non-JSON error body → keep the generic message
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export function apiGet<T>(path: string): Promise<T> {
  return request<T>(path);
}

export function apiPost<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, { method: "POST", body });
}

// Task 8.7: a POST that reports the status instead of throwing. The ask
// endpoint answers 400/503 with the *ask state* itself as the body
// (ADR-044) — not {"detail": ...} — so the page must see both the code
// and the payload to render route, evidence and `error` together. 401/403/
// 422 keep FastAPI's detail body; a non-JSON body arrives as null.

export interface RawResponse {
  status: number;
  body: unknown;
}

export async function apiPostRaw(path: string, body: unknown): Promise<RawResponse> {
  const response = await send(path, { method: "POST", body });
  let parsed: unknown = null;
  try {
    parsed = await response.json();
  } catch {
    // non-JSON body → null; the caller still has the status
  }
  return { status: response.status, body: parsed };
}
