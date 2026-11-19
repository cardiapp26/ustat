/** The server's `detail` string when a request fails, else the thrown message. */
export function requestErrorMessage(e: unknown, fallback = "Request failed"): string {
  const detail = (e as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (e instanceof Error) return e.message;
  return fallback;
}
