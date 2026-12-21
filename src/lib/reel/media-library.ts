/**
 * The media library: what the studio accepts, and how it is stored.
 *
 * Two rules shape this file.
 *
 * First, the bytes the user gave us are never changed. The studio stores
 * what was imported, and anything it makes from that (a lip-synced clip, a
 * generated clip) is stored as a separate, derived asset that says which
 * file it came from.
 *
 * Second, the same file is only stored once. Every import is hashed, and
 * the hash is the key the bytes are stored under, so importing the same
 * footage into a second project reuses the copy that is already there.
 */

import {
  MediaTooLargeError,
  MediaUnreadableError,
  UnsupportedMediaError,
} from "./errors";
import type { MediaKind } from "@/lib/editor";

/** The largest single file the studio will keep. */
export const MAX_MEDIA_BYTES = 256 * 1024 * 1024;

export type SniffedType = {
  kind: MediaKind;
  mimeType: string;
};

function startsWith(bytes: Uint8Array, signature: number[], offset = 0) {
  if (bytes.length < offset + signature.length) return false;
  return signature.every((value, index) => bytes[offset + index] === value);
}

function ascii(bytes: Uint8Array, offset: number, length: number) {
  let text = "";
  for (let index = offset; index < offset + length; index += 1) {
    text += String.fromCharCode(bytes[index] ?? 0);
  }
  return text;
}

/**
 * Works out what a file really is from its first bytes.
 *
 * The browser's `File.type` comes from the operating system and is often
 * empty or wrong, so it is only used to agree with what the bytes say.
 */
export function sniffMediaType(bytes: Uint8Array): SniffedType | null {
  if (startsWith(bytes, [0x1a, 0x45, 0xdf, 0xa3])) {
    // Matroska or WebM: the codec decides, and both hold video.
    return { kind: "video", mimeType: "video/webm" };
  }
  if (ascii(bytes, 4, 4) === "ftyp") {
    const brand = ascii(bytes, 8, 4);
    if (brand.startsWith("qt")) return { kind: "video", mimeType: "video/quicktime" };
    return { kind: "video", mimeType: "video/mp4" };
  }
  if (startsWith(bytes, [0x89, 0x50, 0x4e, 0x47])) {
    return { kind: "image", mimeType: "image/png" };
  }
  if (startsWith(bytes, [0xff, 0xd8, 0xff])) {
    return { kind: "image", mimeType: "image/jpeg" };
  }
  if (ascii(bytes, 0, 4) === "GIF8") {
    return { kind: "image", mimeType: "image/gif" };
  }
  if (ascii(bytes, 0, 4) === "RIFF") {
    const form = ascii(bytes, 8, 4);
    if (form === "WAVE") return { kind: "audio", mimeType: "audio/wav" };
    if (form === "WEBP") return { kind: "image", mimeType: "image/webp" };
  }
  if (ascii(bytes, 0, 3) === "ID3") {
    return { kind: "audio", mimeType: "audio/mpeg" };
  }
  if (startsWith(bytes, [0xff, 0xfb]) || startsWith(bytes, [0xff, 0xf3])) {
    return { kind: "audio", mimeType: "audio/mpeg" };
  }
  if (ascii(bytes, 0, 4) === "OggS") {
    return { kind: "audio", mimeType: "audio/ogg" };
  }
  if (startsWith(bytes, [0x66, 0x4c, 0x61, 0x43])) {
    // FLAC.
    return { kind: "audio", mimeType: "audio/flac" };
  }
  return null;
}

/** A stable content hash, used as the key the bytes are stored under. */
export async function hashBlob(blob: Blob): Promise<string> {
  const buffer = await blob.arrayBuffer();
  const subtle = typeof crypto !== "undefined" ? crypto.subtle : undefined;
  if (subtle) {
    const digest = await subtle.digest("SHA-256", buffer);
    return Array.from(new Uint8Array(digest))
      .map((byte) => byte.toString(16).padStart(2, "0"))
      .join("");
  }
  // A page without Web Crypto (an insecure origin) still gets a stable key.
  // It is weaker than SHA-256 but it only has to separate different files.
  const bytes = new Uint8Array(buffer);
  let hash = 0x811c9dc5;
  for (let index = 0; index < bytes.length; index += 1) {
    hash ^= bytes[index];
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return `fnv1a-${hash.toString(16)}-${bytes.length}`;
}

export type ImportedMedia = {
  hash: string;
  kind: MediaKind;
  mimeType: string;
  size: number;
  name: string;
};

/**
 * Checks a file and works out what it is.
 *
 * The file is read but never rewritten: the bytes that come back are the
 * bytes that go into storage.
 */
export async function inspectMediaFile(file: File): Promise<ImportedMedia> {
  if (file.size === 0) {
    throw new UnsupportedMediaError("That file is empty.");
  }
  if (file.size > MAX_MEDIA_BYTES) {
    throw new MediaTooLargeError(MAX_MEDIA_BYTES);
  }

  let head: Uint8Array;
  try {
    head = new Uint8Array(await file.slice(0, 64).arrayBuffer());
  } catch {
    throw new MediaUnreadableError();
  }

  const sniffed = sniffMediaType(head);
  if (!sniffed) {
    throw new UnsupportedMediaError();
  }

  const declared = file.type ?? "";
  if (declared) {
    const declaredKind = declared.startsWith("video")
      ? "video"
      : declared.startsWith("audio")
        ? "audio"
        : declared.startsWith("image")
          ? "image"
          : "";
    // The bytes decide. A file that claims to be one thing and is another
    // is still accepted, because plenty of real footage has the wrong
    // extension, but the sniffed type is what the studio uses.
    if (declaredKind && declaredKind !== sniffed.kind) {
      // Nothing to do: keep the sniffed type.
    }
  }

  return {
    hash: await hashBlob(file),
    kind: sniffed.kind,
    mimeType: sniffed.mimeType,
    size: file.size,
    name: file.name,
  };
}
