/**
 * Tests for the checked fetch.
 *
 * The point of these tests is that the server will not fetch an address that
 * only it can reach: its own machine, the cloud metadata address, or another
 * host on the private network.
 */

import { afterEach, describe, expect, test } from "bun:test";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";

import {
  ALLOW_PRIVATE_ENV,
  UnsafeTargetError,
  assertSafeTarget,
  isPrivateAddress,
  isPrivateIpv4,
  isPrivateIpv6,
  safeFetch,
} from "@/lib/server/safe-fetch";

/** A small server on this machine, used to check the fetch really works. */
async function startServer(
  handler: (
    request: import("node:http").IncomingMessage,
    response: import("node:http").ServerResponse,
  ) => void,
): Promise<{ url: string; close: () => void }> {
  const server: Server = createServer(handler);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${address.port}`,
    close: () => server.close(),
  };
}

afterEach(() => {
  delete process.env[ALLOW_PRIVATE_ENV];
});

describe("private addresses", () => {
  test("the machine's own addresses are private", () => {
    expect(isPrivateIpv4("127.0.0.1")).toBe(true);
    expect(isPrivateIpv4("127.1.2.3")).toBe(true);
    expect(isPrivateIpv4("0.0.0.0")).toBe(true);
    expect(isPrivateIpv4("10.0.0.5")).toBe(true);
    expect(isPrivateIpv4("172.16.0.1")).toBe(true);
    expect(isPrivateIpv4("172.31.255.254")).toBe(true);
    expect(isPrivateIpv4("192.168.1.1")).toBe(true);
    expect(isPrivateIpv4("100.64.0.1")).toBe(true);
  });

  test("the cloud metadata address is private", () => {
    expect(isPrivateIpv4("169.254.169.254")).toBe(true);
  });

  test("public addresses are public", () => {
    expect(isPrivateIpv4("8.8.8.8")).toBe(false);
    expect(isPrivateIpv4("1.1.1.1")).toBe(false);
    expect(isPrivateIpv4("172.32.0.1")).toBe(false);
    expect(isPrivateIpv4("172.15.0.1")).toBe(false);
    expect(isPrivateIpv4("11.0.0.1")).toBe(false);
  });

  test("ipv6 private ranges are private", () => {
    expect(isPrivateIpv6("::1")).toBe(true);
    expect(isPrivateIpv6("::")).toBe(true);
    expect(isPrivateIpv6("fe80::1")).toBe(true);
    expect(isPrivateIpv6("fd00::1")).toBe(true);
    expect(isPrivateIpv6("fc00::1")).toBe(true);
    expect(isPrivateIpv6("ff02::1")).toBe(true);
    expect(isPrivateIpv6("::ffff:127.0.0.1")).toBe(true);
    expect(isPrivateIpv6("::ffff:8.8.8.8")).toBe(false);
    expect(isPrivateIpv6("2606:4700:4700::1111")).toBe(false);
  });

  test("anything that is not an address is treated as private", () => {
    expect(isPrivateAddress("not-an-address")).toBe(true);
    expect(isPrivateAddress("8.8.8.8")).toBe(false);
  });
});

describe("checking a target", () => {
  test("a loopback address is refused", async () => {
    await expect(assertSafeTarget("http://127.0.0.1:8000/v1/jobs")).rejects.toBeInstanceOf(
      UnsafeTargetError,
    );
  });

  test("the metadata address is refused", async () => {
    await expect(
      assertSafeTarget("http://169.254.169.254/latest/meta-data/"),
    ).rejects.toBeInstanceOf(UnsafeTargetError);
  });

  test("localhost is refused", async () => {
    await expect(assertSafeTarget("http://localhost:8000/")).rejects.toBeInstanceOf(
      UnsafeTargetError,
    );
  });

  test("other schemes are refused", async () => {
    await expect(assertSafeTarget("file:///etc/passwd")).rejects.toBeInstanceOf(
      UnsafeTargetError,
    );
    await expect(assertSafeTarget("gopher://example.com/")).rejects.toBeInstanceOf(
      UnsafeTargetError,
    );
  });

  test("credentials in the URL are refused", async () => {
    await expect(assertSafeTarget("http://user:pass@example.com/")).rejects.toBeInstanceOf(
      UnsafeTargetError,
    );
  });

  test("something that is not a URL is refused", async () => {
    await expect(assertSafeTarget("not a url")).rejects.toBeInstanceOf(
      UnsafeTargetError,
    );
  });

  test("a developer can allow a worker on their own machine", async () => {
    process.env[ALLOW_PRIVATE_ENV] = "1";
    const url = await assertSafeTarget("http://127.0.0.1:8000/v1/jobs");
    expect(url.host).toBe("127.0.0.1:8000");
  });
});

describe("fetching a checked target", () => {
  test("it reaches the target and brings the answer back", async () => {
    process.env[ALLOW_PRIVATE_ENV] = "1";
    const server = await startServer((request, response) => {
      response.writeHead(200, { "Content-Type": "application/json" });
      response.end(JSON.stringify({ ok: true, path: request.url }));
    });

    try {
      const response = await safeFetch(`${server.url}/health`);
      expect(response.status).toBe(200);
      const data = (await response.json()) as { ok: boolean; path: string };
      expect(data.ok).toBe(true);
      expect(data.path).toBe("/health");
    } finally {
      server.close();
    }
  });

  test("a redirect is followed", async () => {
    process.env[ALLOW_PRIVATE_ENV] = "1";
    const server = await startServer((request, response) => {
      if (request.url === "/start") {
        response.writeHead(302, { Location: "/end" });
        response.end();
        return;
      }
      response.writeHead(200, { "Content-Type": "text/plain" });
      response.end("arrived");
    });

    try {
      const response = await safeFetch(`${server.url}/start`);
      expect(response.status).toBe(200);
      expect(await response.text()).toBe("arrived");
    } finally {
      server.close();
    }
  });

  test("a redirect that leads to the metadata address is refused", async () => {
    const server = await startServer((request, response) => {
      response.writeHead(302, {
        Location: "http://169.254.169.254/latest/meta-data/",
      });
      response.end();
    });

    try {
      // The first hop is refused because it is on this machine, and a
      // redirect is never followed without being checked.
      await expect(safeFetch(`${server}/start`)).rejects.toBeInstanceOf(
        UnsafeTargetError,
      );
    } finally {
      server.close();
    }
  });
});
