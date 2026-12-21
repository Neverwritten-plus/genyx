/**
 * Fetching a worker the user named, without the server being tricked into
 * fetching something it should not.
 *
 * The Colab route is handed a URL by the browser and asks the server to fetch
 * it. Without care, that is a way to make the server read things only it can
 * reach: the machine's own services, the cloud metadata address, or another
 * host on the private network.
 *
 * So a URL is only fetched when:
 *
 *  - it is an `http:` or `https:` URL with no credentials in it,
 *  - every address its host resolves to is a public one,
 *  - and every redirect is checked the same way before it is followed.
 *
 * A host that resolves to a private address is refused even when it is asked
 * for by name, so a name that points inward cannot be used. A developer who
 * really is running the worker on their own machine can set
 * `GENYX_ALLOW_PRIVATE_TARGETS=1`, which turns the address check off and is
 * never on by default.
 */

import { lookup } from "node:dns/promises";
import { request as httpRequest } from "node:http";
import { request as httpsRequest } from "node:https";
import { isIP } from "node:net";

export const ALLOW_PRIVATE_ENV = "GENYX_ALLOW_PRIVATE_TARGETS";

export class UnsafeTargetError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "UnsafeTargetError";
  }
}

function privateTargetsAllowed(): boolean {
  const value = process.env[ALLOW_PRIVATE_ENV];
  return value === "1" || value?.toLowerCase() === "true";
}

function ipv4Number(address: string): number | null {
  const parts = address.split(".");
  if (parts.length !== 4) return null;
  let value = 0;
  for (const part of parts) {
    if (!/^\d{1,3}$/.test(part)) return null;
    const byte = Number(part);
    if (byte > 255) return null;
    value = value * 256 + byte;
  }
  return value;
}

function inV4Range(value: number, base: string, prefix: number): boolean {
  const start = ipv4Number(base);
  if (start === null) return false;
  const size = 2 ** (32 - prefix);
  return value >= start && value < start + size;
}

/** True when an IPv4 address is not on the public internet. */
export function isPrivateIpv4(address: string): boolean {
  const value = ipv4Number(address);
  if (value === null) return true;
  const ranges: [string, number][] = [
    ["0.0.0.0", 8],
    ["10.0.0.0", 8],
    ["100.64.0.0", 10],
    ["127.0.0.0", 8],
    ["169.254.0.0", 16],
    ["172.16.0.0", 12],
    ["192.0.0.0", 24],
    ["192.0.2.0", 24],
    ["192.88.99.0", 24],
    ["192.168.0.0", 16],
    ["198.18.0.0", 15],
    ["198.51.100.0", 24],
    ["203.0.113.0", 24],
    ["224.0.0.0", 4],
    ["240.0.0.0", 4],
  ];
  return ranges.some(([base, prefix]) => inV4Range(value, base, prefix));
}

/** True when an IPv6 address is not on the public internet. */
export function isPrivateIpv6(address: string): boolean {
  const lower = address.toLowerCase().split("%")[0];

  // An IPv4 address written inside an IPv6 one is judged as IPv4.
  const mapped = /^::ffff:(\d{1,3}(?:\.\d{1,3}){3})$/.exec(lower);
  if (mapped) return isPrivateIpv4(mapped[1]);
  const hexMapped = /^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(lower);
  if (hexMapped) {
    const high = parseInt(hexMapped[1], 16);
    const low = parseInt(hexMapped[2], 16);
    const embedded = `${high >> 8}.${high & 255}.${low >> 8}.${low & 255}`;
    return isPrivateIpv4(embedded);
  }

  if (lower === "::1" || lower === "::") return true;
  const head = lower.split(":")[0];
  if (head.length > 0) {
    const first = parseInt(head.padStart(4, "0"), 16);
    // fc00::/7 unique local, fe80::/10 link local, fec0::/10 site local.
    if ((first & 0xfe00) === 0xfc00) return true;
    if ((first & 0xffc0) === 0xfe80) return true;
    if ((first & 0xffc0) === 0xfec0) return true;
    // ff00::/8 multicast.
    if ((first & 0xff00) === 0xff00) return true;
  }
  // 2001:db8::/32 documentation, 100::/64 discard.
  if (lower.startsWith("2001:db8")) return true;
  if (lower.startsWith("100:")) return true;
  return false;
}

/** True when an address is one the server should not fetch on someone's behalf. */
export function isPrivateAddress(address: string): boolean {
  const kind = isIP(address);
  if (kind === 4) return isPrivateIpv4(address);
  if (kind === 6) return isPrivateIpv6(address);
  return true;
}

/** The addresses a host name points at. */
export async function resolveAddresses(host: string): Promise<string[]> {
  if (isIP(host)) return [host];
  const found = await lookup(host, { all: true, verbatim: true });
  return found.map((entry) => entry.address);
}

/**
 * Checks a URL is one the server may fetch.
 *
 * The address check is done on every address the host resolves to, so a name
 * that answers with both a public and a private address is refused.
 */
export async function assertSafeTarget(raw: string): Promise<URL> {
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    throw new UnsafeTargetError("That address is not a valid URL.");
  }

  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new UnsafeTargetError("Only http and https addresses can be reached.");
  }
  if (url.username || url.password) {
    throw new UnsafeTargetError("That address must not carry credentials.");
  }
  if (!url.hostname) {
    throw new UnsafeTargetError("That address has no host in it.");
  }

  if (privateTargetsAllowed()) return url;

  if (url.hostname.toLowerCase() === "localhost" || url.hostname.toLowerCase().endsWith(".localhost")) {
    throw new UnsafeTargetError("That address points at this machine.");
  }

  let addresses: string[];
  try {
    addresses = await resolveAddresses(url.hostname);
  } catch {
    throw new UnsafeTargetError("That host could not be looked up.");
  }
  if (addresses.length === 0) {
    throw new UnsafeTargetError("That host could not be looked up.");
  }
  for (const address of addresses) {
    if (isPrivateAddress(address)) {
      throw new UnsafeTargetError(
        "That address is on a private network. A worker on your own machine can be allowed with GENYX_ALLOW_PRIVATE_TARGETS=1.",
      );
    }
  }
  return url;
}

export type SafeFetchOptions = {
  /** How many redirects may be followed. */
  maxRedirects?: number;
  /** Extra headers for the request. */
  headers?: Record<string, string>;
  method?: string;
  body?: BodyInit | null;
  timeoutMs?: number;
};

type CheckedTarget = {
  url: URL;
  /** The address the connection is pinned to, when one could be worked out. */
  address: string | null;
};

/**
 * Checks a URL and works out which address to talk to.
 *
 * The address is looked up once, here, and the connection is then made to
 * that address. The name is not looked up again when the connection is
 * opened, so a name that changes its answer between the check and the
 * request cannot send the server somewhere else.
 */
async function checkTarget(raw: string): Promise<CheckedTarget> {
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    throw new UnsafeTargetError("That address is not a valid URL.");
  }

  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new UnsafeTargetError("Only http and https addresses can be reached.");
  }
  if (url.username || url.password) {
    throw new UnsafeTargetError("That address must not carry credentials.");
  }
  if (!url.hostname) {
    throw new UnsafeTargetError("That address has no host in it.");
  }

  const hostname = url.hostname.toLowerCase();
  if (!privateTargetsAllowed()) {
    if (hostname === "localhost" || hostname.endsWith(".localhost")) {
      throw new UnsafeTargetError("That address points at this machine.");
    }
  }

  let addresses: string[];
  try {
    addresses = await resolveAddresses(url.hostname);
  } catch {
    throw new UnsafeTargetError("That host could not be looked up.");
  }
  if (addresses.length === 0) {
    throw new UnsafeTargetError("That host could not be looked up.");
  }

  if (!privateTargetsAllowed()) {
    for (const address of addresses) {
      if (isPrivateAddress(address)) {
        throw new UnsafeTargetError(
          "That address is on a private network. A worker on your own machine can be allowed with GENYX_ALLOW_PRIVATE_TARGETS=1.",
        );
      }
    }
  }

  return { url, address: addresses[0] };
}

/**
 * Makes one request to a target, to the address that was checked.
 *
 * The name in the address is kept for the certificate and the `Host` header,
 * but the connection itself is made to the address that was checked, so a
 * name that answers differently the second time cannot move the request.
 */
async function pinnedRequest(
  target: CheckedTarget,
  options: SafeFetchOptions,
): Promise<Response> {
  const request =
    target.url.protocol === "https:" ? httpsRequest : httpRequest;
  const address = target.address;
  const hostname = target.url.hostname;

  return new Promise<Response>((resolve, reject) => {
    const req = request(
      {
        protocol: target.url.protocol,
        hostname,
        port: target.url.port || (target.url.protocol === "https:" ? 443 : 80),
        path: `${target.url.pathname}${target.url.search}`,
        method: options.method ?? "GET",
        headers: options.headers,
        servername: hostname,
        // The connection goes to the address that was checked, not to
        // whatever the name answers with now.
        lookup: (
          _host: string,
          lookupOptions: { all?: boolean } | unknown,
          callback: (
            error: NodeJS.ErrnoException | null,
            address: string | { address: string; family: number }[],
            family?: number,
          ) => void,
        ) => {
          if (!address) {
            callback(new Error("No address to connect to."), "", 0);
            return;
          }
          const family = isIP(address);
          const wantsAll =
            typeof lookupOptions === "object" &&
            lookupOptions !== null &&
            (lookupOptions as { all?: boolean }).all === true;
          if (wantsAll) {
            callback(null, [{ address, family }]);
            return;
          }
          callback(null, address, family);
        },
        timeout: options.timeoutMs ?? 30_000,
      },
      (response: import("node:http").IncomingMessage) => {
        const chunks: Buffer[] = [];
        response.on("data", (chunk: Buffer) => chunks.push(chunk));
        response.on("end", () => {
          const body = Buffer.concat(chunks);
          resolve(
            new Response(new Uint8Array(body), {
              status: response.statusCode ?? 502,
              headers: response.headers as Record<string, string>,
            }),
          );
        });
        response.on("error", reject);
      },
    );

    req.on("timeout", () => {
      req.destroy(new Error("The request timed out."));
    });
    req.on("error", reject);

    if (options.body) {
      req.write(
        typeof options.body === "string"
          ? options.body
          : Buffer.from(new Uint8Array(options.body as ArrayBuffer)),
      );
    }
    req.end();
  });
}

/**
 * Fetches a URL after checking it, and checks every redirect it is given.
 *
 * Redirects are followed by hand rather than by the fetch engine, so each
 * hop is put through the same checks as the first one.
 */
export async function safeFetch(
  raw: string,
  options: SafeFetchOptions = {},
): Promise<Response> {
  const maxRedirects = options.maxRedirects ?? 3;
  let target = raw;

  for (let hop = 0; hop <= maxRedirects; hop += 1) {
    const checked = await checkTarget(target);
    const response = await pinnedRequest(checked, options);

    const location = response.headers.get("location");
    const isRedirect = response.status >= 300 && response.status < 400 && location;
    if (!isRedirect) return response;

    if (hop === maxRedirects) {
      throw new UnsafeTargetError("That address redirected too many times.");
    }
    target = new URL(location, checked.url).toString();
  }

  throw new UnsafeTargetError("That address redirected too many times.");
}
