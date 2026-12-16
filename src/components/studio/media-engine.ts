"use client";

import { useCallback, useEffect, useMemo, useRef } from "react";

import {
  type MediaAsset,
  type MediaElements,
  type Project,
  clamp,
  clipEnd,
  sourceTimeFor,
} from "@/lib/editor";

export type MediaEngine = {
  /** Creates (or resumes) the WebAudio graph. Returns null when unsupported. */
  ensureAudio: () => AudioContext | null;
  /** Lines every media element up with the playhead and applies clip volume. */
  syncMedia: (time: number, playing: boolean) => void;
  /** The master gain node, used to tap audio into an export recorder. */
  getMaster: () => GainNode | null;
  /** Pauses every element and silences the mix. */
  pauseAll: () => void;
};

/**
 * Owns the hidden media elements and the WebAudio graph.
 *
 * The elements live in a fixed, off-screen host so the browser keeps decoding
 * them while they are drawn onto the preview canvas. Each element is wired
 * through its own gain node, which is how per-clip volume works.
 */
export function useMediaEngine(
  project: Project,
  assets: MediaAsset[],
  assetsMap: Map<string, MediaAsset>,
  mediaRef: React.MutableRefObject<MediaElements>,
): MediaEngine {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const masterRef = useRef<GainNode | null>(null);
  const gainsRef = useRef<Map<string, GainNode>>(new Map());
  const projectRef = useRef(project);
  const assetsMapRef = useRef(assetsMap);

  projectRef.current = project;
  assetsMapRef.current = assetsMap;

  /**
   * Wires every element that is not on the graph yet.
   *
   * The audio context is only created once the user has interacted with the
   * page, so elements imported before that moment are connected late.
   */
  const connectPending = useCallback(() => {
    const ctx = ctxRef.current;
    const master = masterRef.current;
    if (!ctx || !master) return;
    for (const [id, element] of mediaRef.current.entries()) {
      if (gainsRef.current.has(id)) continue;
      if (!(element instanceof HTMLMediaElement)) continue;
      try {
        const source = ctx.createMediaElementSource(element);
        const gain = ctx.createGain();
        gain.gain.value = 1;
        source.connect(gain);
        gain.connect(master);
        gainsRef.current.set(id, gain);
      } catch {
        // The element was already connected to a graph; leave it unfiltered.
      }
    }
  }, [mediaRef]);

  const ensureAudio = useCallback(() => {
    if (typeof window === "undefined") return null;
    if (!ctxRef.current) {
      const Ctor =
        window.AudioContext ??
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!Ctor) return null;
      try {
        const ctx = new Ctor();
        const master = ctx.createGain();
        master.gain.value = 1;
        master.connect(ctx.destination);
        ctxRef.current = ctx;
        masterRef.current = master;
      } catch {
        return null;
      }
    }
    if (ctxRef.current.state === "suspended") {
      void ctxRef.current.resume().catch(() => undefined);
    }
    connectPending();
    return ctxRef.current;
  }, [connectPending]);

  useEffect(() => {
    if (typeof document === "undefined") return;

    if (!hostRef.current) {
      const host = document.createElement("div");
      host.dataset.honeyMediaHost = "true";
      host.style.cssText =
        "position:fixed;left:-10000px;top:0;width:1px;height:1px;overflow:hidden;pointer-events:none;";
      document.body.appendChild(host);
      hostRef.current = host;
    }
    const host = hostRef.current;

    for (const asset of assets) {
      if (mediaRef.current.has(asset.id)) continue;

      if (asset.kind === "image") {
        const image = new window.Image();
        image.crossOrigin = "anonymous";
        image.src = asset.url;
        mediaRef.current.set(asset.id, image);
        continue;
      }

      const element = document.createElement(
        asset.kind === "audio" ? "audio" : "video",
      ) as HTMLMediaElement;
      element.crossOrigin = "anonymous";
      element.src = asset.url;
      element.preload = "auto";
      element.volume = 1;
      if (element instanceof HTMLVideoElement) element.playsInline = true;
      host.appendChild(element);
      mediaRef.current.set(
        asset.id,
        element as HTMLVideoElement | HTMLAudioElement,
      );
    }

    for (const [id, element] of Array.from(mediaRef.current.entries())) {
      if (assets.some((asset) => asset.id === id)) continue;
      if (element instanceof HTMLMediaElement) {
        element.pause();
        element.removeAttribute("src");
        element.load?.();
        element.remove();
      }
      mediaRef.current.delete(id);
      gainsRef.current.delete(id);
    }
  }, [assets, mediaRef]);

  useEffect(() => {
    return () => {
      for (const [id, element] of Array.from(mediaRef.current.entries())) {
        if (element instanceof HTMLMediaElement) {
          element.pause();
          element.removeAttribute("src");
          element.load?.();
          element.remove();
        }
        mediaRef.current.delete(id);
      }
      gainsRef.current.clear();
      const ctx = ctxRef.current;
      ctxRef.current = null;
      masterRef.current = null;
      void ctx?.close().catch(() => undefined);
      hostRef.current?.remove();
      hostRef.current = null;
    };
  }, [mediaRef]);

  /* ------------------------------------------------------------------ */
  /* Sync                                                                */
  /* ------------------------------------------------------------------ */

  const syncMedia = useCallback(
    (time: number, playing: boolean) => {
      const current = projectRef.current;
      const map = assetsMapRef.current;

      for (const clip of current.clips) {
        if (!clip.assetId) continue;
        const asset = map.get(clip.assetId);
        const element = mediaRef.current.get(clip.assetId);
        if (!asset || !element || !(element instanceof HTMLMediaElement)) continue;

        const gain = gainsRef.current.get(clip.assetId);
        const active = time >= clip.start && time < clipEnd(clip);

        if (!active) {
          if (!element.paused) element.pause();
          if (gain) gain.gain.value = 0;
          continue;
        }

        const limit = Math.max(0, (asset.duration || element.duration || 0) - 0.02);
        const expected = clamp(sourceTimeFor(clip, time), 0, limit);

        if (playing) {
          if (element.paused) {
            try {
              element.currentTime = expected;
            } catch {
              // not seekable yet
            }
            void element.play().catch(() => undefined);
          } else if (Math.abs(element.currentTime - expected) > 0.35) {
            try {
              element.currentTime = expected;
            } catch {
              // not seekable yet
            }
          }
        } else {
          if (!element.paused) element.pause();
          if (Math.abs(element.currentTime - expected) > 0.04) {
            try {
              element.currentTime = expected;
            } catch {
              // not seekable yet
            }
          }
        }

        if (gain) gain.gain.value = clamp(clip.volume, 0, 1);
      }
    },
    [mediaRef],
  );

  const getMaster = useCallback(() => masterRef.current, []);

  const pauseAll = useCallback(() => {
    for (const element of mediaRef.current.values()) {
      if (element instanceof HTMLMediaElement && !element.paused) element.pause();
    }
    for (const gain of gainsRef.current.values()) gain.gain.value = 0;
  }, [mediaRef]);

  return useMemo(
    () => ({ ensureAudio, syncMedia, getMaster, pauseAll }),
    [ensureAudio, getMaster, pauseAll, syncMedia],
  );
}
