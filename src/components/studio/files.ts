"use client";

import { type MediaAsset, type MediaKind, uid } from "@/lib/editor";

export function mediaKindFor(file: File): MediaKind | null {
  if (file.type.startsWith("video")) return "video";
  if (file.type.startsWith("audio")) return "audio";
  if (file.type.startsWith("image")) return "image";
  return null;
}

export type MediaMeta = { duration: number; width: number; height: number };

/** Reads the intrinsic size and duration of a media URL. */
export function probeMedia(url: string, kind: MediaKind): Promise<MediaMeta> {
  return new Promise((resolve) => {
    if (kind === "image") {
      const image = new window.Image();
      image.onload = () =>
        resolve({
          duration: 5,
          width: image.naturalWidth,
          height: image.naturalHeight,
        });
      image.onerror = () => resolve({ duration: 5, width: 0, height: 0 });
      image.src = url;
      return;
    }
    const element = document.createElement(
      kind === "audio" ? "audio" : "video",
    ) as HTMLMediaElement;
    const finish = () => {
      const video = element as HTMLVideoElement;
      const duration = Number.isFinite(element.duration)
        ? element.duration
        : kind === "audio"
          ? 0
          : 10;
      resolve({
        duration,
        width: video.videoWidth || 0,
        height: video.videoHeight || 0,
      });
    };
    element.onloadedmetadata = finish;
    element.onerror = () =>
      resolve({ duration: kind === "audio" ? 0 : 10, width: 0, height: 0 });
    element.src = url;
  });
}

export function mediaKindFromName(name: string): MediaKind | null {
  const lower = name.toLowerCase();
  if (lower.endsWith(".mp4") || lower.endsWith(".webm") || lower.endsWith(".mov")) {
    return "video";
  }
  if (lower.endsWith(".mp3") || lower.endsWith(".wav") || lower.endsWith(".m4a")) {
    return "audio";
  }
  if (lower.endsWith(".png") || lower.endsWith(".jpg") || lower.endsWith(".jpeg")) {
    return "image";
  }
  return null;
}

/**
 * Builds a timeline-ready asset from a file the user picked.
 *
 * The kind can be given by the caller when the file's own bytes have
 * already been checked, which is more reliable than the extension or the
 * type the operating system reported.
 */
export async function assetFromFile(
  file: File,
  kind?: MediaKind,
): Promise<MediaAsset | null> {
  const mediaKind = kind ?? mediaKindFor(file) ?? mediaKindFromName(file.name);
  if (!mediaKind) return null;
  const url = URL.createObjectURL(file);
  const meta = await probeMedia(url, mediaKind);
  return {
    id: uid("asset"),
    name: file.name,
    kind: mediaKind,
    url,
    file,
    duration: meta.duration,
    width: meta.width,
    height: meta.height,
  };
}

/** Builds an asset from a blob produced by the app (AI render, lip sync...). */
export async function assetFromBlob(
  blob: Blob,
  name: string,
  kind: MediaKind,
): Promise<MediaAsset> {
  const file = new File([blob], name, { type: blob.type || "video/mp4" });
  const url = URL.createObjectURL(blob);
  const meta = await probeMedia(url, kind);
  return {
    id: uid("asset"),
    name,
    kind,
    url,
    file,
    duration: meta.duration,
    width: meta.width,
    height: meta.height,
  };
}
