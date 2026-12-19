/**
 * Brand header compatibility.
 *
 * The GENYX rebrand keeps the historical `X-Honey-*` response headers so
 * existing clients, saved notebooks and dashboards keep working. Every
 * header is mirrored to its `X-Genyx-*` twin, so new code can use the
 * current names without giving up the old ones.
 */
export function withBrandHeaders(
  headers: Record<string, string | number | undefined>,
): Record<string, string> {
  const out: Record<string, string> = {};

  for (const [key, value] of Object.entries(headers)) {
    if (value === undefined) continue;
    out[key] = String(value);
    if (key.toLowerCase().startsWith("x-honey-")) {
      out[`X-Genyx-${key.slice("X-Honey-".length)}`] = String(value);
    }
  }

  return out;
}
