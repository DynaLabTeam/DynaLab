/** Thin fetch wrapper: typed JSON, X-User-Id auth, structured errors incl. 429 Retry-After. */

/** API origin/prefix, set at build time (e.g. "/upsidemd/api"); "" uses the dev/preview proxy. */
export const API_BASE: string = (import.meta.env.VITE_API_BASE ?? "").replace(/\/+$/, "");

/** Whether cloud workers are expected to pick up queued jobs on this deployment. */
export const CLOUD_WORKERS_ENABLED: boolean = (import.meta.env.VITE_CLOUD_WORKERS ?? "true") !== "false";

/** Prefix an API path ("/v1/jobs", "/health") with the configured API base. */
export function apiUrl(path: string): string {
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

/** Resolve a static asset under the app's base path (import.meta.env.BASE_URL). */
export function assetUrl(path: string): string {
  return `${import.meta.env.BASE_URL}${path.replace(/^\/+/, "")}`;
}

export class ApiError extends Error {
  status: number;
  retryAfter: number | null; // seconds, from Retry-After on 429/503
  detail: string;

  constructor(status: number, detail: string, retryAfter: number | null) {
    super(status === 429 ? rateLimitText(retryAfter) : `${status}: ${detail}`);
    this.status = status;
    this.detail = detail;
    this.retryAfter = retryAfter;
  }

  get rateLimited(): boolean {
    return this.status === 429;
  }
  /** Endpoint not deployed on this server (yet). */
  get notDeployed(): boolean {
    return this.status === 404 || this.status === 405 || this.status === 501;
  }
}

function rateLimitText(retryAfter: number | null): string {
  return retryAfter != null
    ? `Rate limited by the server. Try again in ${retryAfter} s.`
    : "Rate limited by the server. Try again shortly.";
}

export function parseRetryAfter(value: string | null): number | null {
  if (!value) return null;
  const secs = Number(value);
  if (Number.isFinite(secs)) return Math.max(0, Math.ceil(secs));
  const date = Date.parse(value);
  if (Number.isFinite(date)) return Math.max(0, Math.ceil((date - Date.now()) / 1000));
  return null;
}

async function readDetail(res: Response): Promise<string> {
  const text = await res.text().catch(() => "");
  if (!text) return res.statusText || "request failed";
  try {
    const body = JSON.parse(text);
    const d = body?.detail ?? body?.message ?? body;
    if (typeof d === "string") return d;
    if (Array.isArray(d)) {
      return d
        .map((e) => {
          if (typeof e === "string") return e;
          const where = (e.loc || []).slice(1).join(".");
          const msg = String(e.msg ?? JSON.stringify(e)).replace(/^Value error, /, "");
          return where ? `${where}: ${msg}` : msg;
        })
        .join("; ");
    }
    return JSON.stringify(d);
  } catch {
    return text.slice(0, 300);
  }
}

export interface RequestOpts {
  userId?: string | null;
  method?: string;
  json?: unknown;
  body?: BodyInit;
  signal?: AbortSignal;
  headers?: Record<string, string>;
}

export async function request(path: string, opts: RequestOpts = {}): Promise<Response> {
  const headers: Record<string, string> = { ...(opts.headers ?? {}) };
  if (opts.userId) headers["X-User-Id"] = opts.userId;
  let body = opts.body;
  if (opts.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.json);
  }
  const res = await fetch(apiUrl(path), {
    method: opts.method ?? (body !== undefined ? "POST" : "GET"),
    headers,
    body,
    signal: opts.signal,
  });
  if (!res.ok) {
    throw new ApiError(res.status, await readDetail(res), parseRetryAfter(res.headers.get("Retry-After")));
  }
  return res;
}

export async function getJson<T>(path: string, opts: RequestOpts = {}): Promise<T> {
  const res = await request(path, opts);
  return (await res.json()) as T;
}

export function errorText(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return String(err);
}

export function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
