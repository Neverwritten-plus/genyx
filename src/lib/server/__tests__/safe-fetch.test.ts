/**
 * Tests for the checked fetch.
 *
 * The point of these tests is that the server will not fetch an address that
 * only it can reach: its own machine, the cloud metadata address, or another
 * host on the private network.
 */

import { afterEach, describe, expect, test } from "bun:test";

import {
  ALLOW_PRIVATE_ENV,
  UnsafeTargetError,
  assertSafeTarget,
  isPrivateAddress,
  isPrivateIpv4,
  isPrivateIpv6,
} from "@/lib/server/safe-fetch";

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
