"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import fixWebmDuration from "fix-webm-duration";
import {
  AudioLines,
  Check,
  ChevronLeft,
  ChevronRight,
  Crop,
  Download,
  Film,
  Image as ImageIcon,
  Layers,
  Loader2,
  Mic,
  Music,
  Pause,
  Play,
  Plus,
  Scissors,
  Settings2,
  Sparkles,
  Trash2,
  TriangleAlert,
  Type,
  Upload,
  Wand2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import {
  ASPECTS,
  type AspectKey,
  type Clip,
  type ClipKind,
  type MediaAsset,
  type MediaElements,
  type MediaKind,
  type Project,
  clamp,
  clipEnd,
  drawFrame,
  formatTime,
  makeAssetClip,
  makeTextClip,
  projectDuration,
  sourceTimeFor,
  uid,
} from "@/lib/editor";
import { cn } from "@/lib/utils";

type Tool = "media" | "text" | "audio" | "lipsync";

const TOOLS: { key: Tool; label: string; icon: typeof Film }[] = [
  { key: "media", label: "Media", icon: ImageIcon },
  { key: "text", label: "Text", icon: Type },
  { key: "audio", label: "Audio", icon: Music },
  { key: "lipsync", label: "Lip sync", icon: Mic },
];

const TRACKS: { kind: ClipKind; label: string; color: string }[] = [
  { kind: "video", label: "Video", color: "bg-sky-500/80 border-sky-300/40" },
  { kind: "text", label: "Text", color: "bg-amber-500/80 border-amber-300/40" },
  { kind: "audio", label: "Audio", color: "bg-emerald-500/80 border-emerald-300/40" },
];

const initialProject = (): Project => ({
  name: "Untitled project",
  width: ASPECTS["16:9"].width,
  height: ASPECTS["16:9"].height,
  fps: 30,
  clips: [],
});

function probe(url: string, kind: MediaKind) {
  return new Promise<{ duration: number; width: number; height: number }>((resolve) => {
    if (kind === "image") {
      const img = new window.Image();
      img.onload = () =>
        resolve({ duration: 5, width: img.naturalWidth, height: img.naturalHeight });
      img.onerror = () => resolve({ duration: 5, width: 0, height: 0 });
      img.src = url;
      return;
    }
    const el = document.createElement(
      kind === "audio" ? "audio" : "video",
    ) as HTMLMediaElement;
    const finish = () => {
      const video = el as HTMLVideoElement;
      const duration = Number.isFinite(el.duration) ? el.duration : kind === "audio" ? 0 : 10;
      resolve({
        duration,
        width: video.videoWidth || 0,
        height: video.videoHeight || 0,
      });
    };
    el.onloadedmetadata = finish;
    el.onerror = () => resolve({ duration: kind === "audio" ? 0 : 10, width: 0, height: 0 });
    el.src = url;
  });
}

function SliderRow({
  label,
  value,
  min,
  max,
  step = 0.01,
  suffix = "",
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  suffix?: string;
  onChange: (value: number) => void;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-xs">
        <span className="text-muted-foreground">{label}</span>
        <span className="tabular-nums text-foreground">
          {Number.isInteger(step) ? Math.round(value) : value.toFixed(2)}
          {suffix}
        </span>
      </div>
      <Slider
        min={min}
        max={max}
        step={step}
        value={[value]}
        onValueChange={([next]) => onChange(next)}
      />
    </div>
  );
}

function Section({
  title,
  icon: Icon,
  children,
}: {
  title: string;
  icon: typeof Film;
  children: React.ReactNode;
}) {
  return (
    <section className="space-y-3 border-t border-border pt-4 first:border-t-0 first:pt-0">
      <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
        <Icon className="size-3.5" aria-hidden />
        {title}
      </h3>
      {children}
    </section>
  );
}

export function VideoStudio() {
  const [project, setProject] = useState<Project>(initialProject);
  const [assets, setAssets] = useState<MediaAsset[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [tool, setTool] = useState<Tool>("media");
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [progress, setProgress] = useState(0);
  const [exportUrl, setExportUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pps, setPps] = useState(64);
  const [lipVideoId, setLipVideoId] = useState("");
  const [lipAudioId, setLipAudioId] = useState("");
  const [lipStrength, setLipStrength] = useState(0.35);
  const [lipBusy, setLipBusy] = useState(false);
  const [lipMessage, setLipMessage] = useState<string | null>(null);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const hiddenRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const mediaRef = useRef<MediaElements>(new Map());
  const rafRef = useRef(0);
  const timeRef = useRef(0);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const masterRef = useRef<GainNode | null>(null);
  const gainsRef = useRef<Map<string, GainNode>>(new Map());
  const ppsRef = useRef(pps);
  ppsRef.current = pps;

  const assetsMap = useMemo(
    () => new Map(assets.map((asset) => [asset.id, asset])),
    [assets],
  );
  const selected = project.clips.find((clip) => clip.id === selectedId) ?? null;
  const total = Math.max(projectDuration(project), 6);

  const ensureAudio = useCallback(() => {
    if (typeof window === "undefined") return null;
    if (!audioCtxRef.current) {
      const Ctor =
        window.AudioContext ??
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!Ctor) return null;
      const ctx = new Ctor();
      const master = ctx.createGain();
      master.gain.value = 1;
      master.connect(ctx.destination);
      audioCtxRef.current = ctx;
      masterRef.current = master;
    }
    if (audioCtxRef.current.state === "suspended") {
      void audioCtxRef.current.resume().catch(() => undefined);
    }
    return audioCtxRef.current;
  }, []);

  const getGain = useCallback(
    (assetId: string, el: HTMLMediaElement) => {
      const ctx = ensureAudio();
      if (!ctx || !masterRef.current) return null;
      const existing = gainsRef.current.get(assetId);
      if (existing) return existing;
      try {
        const source = ctx.createMediaElementSource(el);
        const gain = ctx.createGain();
        gain.gain.value = 1;
        source.connect(gain);
        gain.connect(masterRef.current);
        gainsRef.current.set(assetId, gain);
        return gain;
      } catch {
        return null;
      }
    },
    [ensureAudio],
  );

  const syncMedia = useCallback(
    (t: number, playingNow: boolean) => {
      ensureAudio();
      for (const clip of project.clips) {
        if (!clip.assetId) continue;
        const asset = assetsMap.get(clip.assetId);
        const el = mediaRef.current.get(clip.assetId);
        if (!asset || !el || !(el instanceof HTMLMediaElement)) continue;
        const active = t >= clip.start && t < clipEnd(clip);
        const gain = getGain(clip.assetId, el);
        if (!active) {
          if (!el.paused) el.pause();
          if (gain) gain.gain.value = 0;
          continue;
        }
        const expected = clamp(
          sourceTimeFor(clip, t),
          0,
          Math.max(0, (asset.duration || el.duration || 0) - 0.02),
        );
        if (playingNow) {
          if (el.paused) {
            try {
              el.currentTime = expected;
            } catch {
              // not seekable yet
            }
            el.play().catch(() => undefined);
          } else if (Math.abs(el.currentTime - expected) > 0.35) {
            try {
              el.currentTime = expected;
            } catch {
              // not seekable yet
            }
          }
        } else {
          if (!el.paused) el.pause();
          try {
            el.currentTime = expected;
          } catch {
            // not seekable yet
          }
        }
        if (gain) gain.gain.value = clamp(clip.volume, 0, 1);
      }
    },
    [assetsMap, ensureAudio, getGain, project],
  );

  const draw = useCallback(
    (t: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      drawFrame(ctx, project, assetsMap, mediaRef.current, t);
    },
    [assetsMap, project],
  );

  useEffect(() => {
    const container = hiddenRef.current;
    if (!container) return;
    for (const asset of assets) {
      if (mediaRef.current.has(asset.id)) continue;
      if (asset.kind === "image") {
        const img = new window.Image();
        img.crossOrigin = "anonymous";
        img.src = asset.url;
        mediaRef.current.set(asset.id, img);
        continue;
      }
      const el = document.createElement(
        asset.kind === "audio" ? "audio" : "video",
      ) as HTMLMediaElement;
      el.src = asset.url;
      el.preload = "auto";
      el.crossOrigin = "anonymous";
      el.muted = false;
      el.style.display = "none";
      if (el instanceof HTMLVideoElement) el.playsInline = true;
      container.appendChild(el);
      mediaRef.current.set(asset.id, el as unknown as HTMLVideoElement);
    }
    for (const [id, el] of mediaRef.current) {
      if (assets.some((asset) => asset.id === id)) continue;
      if (el instanceof HTMLMediaElement) el.pause();
      mediaRef.current.delete(id);
    }
  }, [assets]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = project.width;
    canvas.height = project.height;
    draw(timeRef.current);
  }, [draw, project.height, project.width]);

  useEffect(() => {
    if (!playing) {
      cancelAnimationFrame(rafRef.current);
      syncMedia(timeRef.current, false);
      return;
    }
    const started = performance.now() - timeRef.current * 1000;
    const duration = projectDuration(project);
    const tick = () => {
      const t = (performance.now() - started) / 1000;
      if (t >= duration) {
        timeRef.current = duration;
        setTime(duration);
        draw(duration);
        syncMedia(duration, false);
        setPlaying(false);
        return;
      }
      timeRef.current = t;
      setTime(t);
      draw(t);
      syncMedia(t, true);
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafRef.current);
  }, [draw, playing, project, syncMedia]);

  useEffect(() => {
    return () => {
      cancelAnimationFrame(rafRef.current);
      audioCtxRef.current?.close().catch(() => undefined);
    };
  }, []);

  const seek = useCallback(
    (t: number) => {
      const next = clamp(t, 0, projectDuration(project));
      setPlaying(false);
      timeRef.current = next;
      setTime(next);
      draw(next);
      syncMedia(next, false);
    },
    [draw, project, syncMedia],
  );

  const togglePlay = useCallback(() => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (projectDuration(project) <= 0) return;
    if (timeRef.current >= projectDuration(project) - 0.05) {
      timeRef.current = 0;
      setTime(0);
    }
    ensureAudio();
    setPlaying(true);
  }, [ensureAudio, playing, project]);

  const setClip = useCallback((id: string, updater: (clip: Clip) => Clip) => {
    setProject((current) => ({
      ...current,
      clips: current.clips.map((clip) => (clip.id === id ? updater(clip) : clip)),
    }));
  }, []);

  const removeClip = useCallback(
    (id: string) => {
      setProject((current) => ({
        ...current,
        clips: current.clips.filter((clip) => clip.id !== id),
      }));
      setSelectedId((current) => (current === id ? null : current));
    },
    [],
  );

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && /INPUT|TEXTAREA|SELECT/.test(target.tagName)) return;
      if (event.code === "Space") {
        event.preventDefault();
        togglePlay();
      }
      if ((event.key === "Delete" || event.key === "Backspace") && selectedId) {
        event.preventDefault();
        removeClip(selectedId);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [removeClip, selectedId, togglePlay]);

  const addFiles = useCallback(async (files: FileList | File[]) => {
    const incoming = Array.from(files);
    const created: MediaAsset[] = [];
    for (const file of incoming) {
      const kind: MediaKind | null = file.type.startsWith("video")
        ? "video"
        : file.type.startsWith("audio")
          ? "audio"
          : file.type.startsWith("image")
            ? "image"
            : null;
      if (!kind) continue;
      const url = URL.createObjectURL(file);
      const meta = await probe(url, kind);
      created.push({
        id: uid("asset"),
        name: file.name,
        kind,
        url,
        file,
        duration: meta.duration,
        width: meta.width,
        height: meta.height,
      });
    }
    if (created.length === 0) {
      toast.error("Use a video, image or audio file.");
      return;
    }
    setAssets((current) => [...current, ...created]);
    toast.success(`${created.length} file${created.length > 1 ? "s" : ""} added`);
  }, []);

  const addAssetToTimeline = useCallback(
    (asset: MediaAsset) => {
      const trackKind: ClipKind = asset.kind === "audio" ? "audio" : "video";
      const start = Math.max(
        0,
        ...project.clips
          .filter((clip) => clip.kind === trackKind)
          .map((clip) => clipEnd(clip)),
      );
      const clip = makeAssetClip(asset, start);
      setProject((current) => ({ ...current, clips: [...current.clips, clip] }));
      setSelectedId(clip.id);
    },
    [project.clips],
  );

  const addText = useCallback(
    (preset: "title" | "subtitle" | "caption") => {
      const start = timeRef.current;
      const clip = makeTextClip(start, preset === "title" ? "Your title" : preset === "subtitle" ? "A subtitle line" : "Caption");
      if (preset === "subtitle") {
        clip.fontSize = 0.055;
        clip.y = 0.28;
      }
      if (preset === "caption") {
        clip.fontSize = 0.045;
        clip.y = 0.36;
        clip.bold = false;
      }
      setProject((current) => ({ ...current, clips: [...current.clips, clip] }));
      setSelectedId(clip.id);
      setTool("text");
    },
    [],
  );

  const splitClip = useCallback(() => {
    if (!selected) return;
    const t = timeRef.current;
    if (t <= selected.start + 0.1 || t >= clipEnd(selected) - 0.1) {
      toast.error("Move the playhead inside the clip to split.");
      return;
    }
    const left = t - selected.start;
    const right: Clip = {
      ...selected,
      id: uid("clip"),
      start: t,
      duration: selected.duration - left,
      inPoint: selected.inPoint + left * selected.speed,
    };
    setClip(selected.id, (clip) => ({ ...clip, duration: left }));
    setProject((current) => ({ ...current, clips: [...current.clips, right] }));
    setSelectedId(right.id);
    toast.success("Clip split");
  }, [selected, setClip]);

  const duplicateClip = useCallback(() => {
    if (!selected) return;
    const copy: Clip = { ...selected, id: uid("clip"), start: clipEnd(selected) };
    setProject((current) => ({ ...current, clips: [...current.clips, copy] }));
    setSelectedId(copy.id);
  }, [selected]);

  const beginDrag = useCallback(
    (event: React.PointerEvent, clip: Clip, mode: "move" | "left" | "right") => {
      event.stopPropagation();
      event.preventDefault();
      setSelectedId(clip.id);
      const startX = event.clientX;
      const origin = { start: clip.start, duration: clip.duration, inPoint: clip.inPoint };
      const asset = clip.assetId ? assetsMap.get(clip.assetId) : undefined;
      const maxDuration = asset ? Math.max(0.2, (asset.duration - origin.inPoint) / clip.speed) : 3600;
      const move = (ev: PointerEvent) => {
        const delta = (ev.clientX - startX) / ppsRef.current;
        if (mode === "move") {
          const nextStart = clamp(origin.start + delta, 0, Math.max(0, total - origin.duration));
          setClip(clip.id, (current) => ({ ...current, start: nextStart }));
        } else if (mode === "left") {
          const shift = clamp(delta, -origin.start, origin.duration - 0.2);
          setClip(clip.id, (current) => ({
            ...current,
            start: origin.start + shift,
            duration: origin.duration - shift,
            inPoint: Math.max(0, origin.inPoint + shift * current.speed),
          }));
        } else {
          const nextDuration = clamp(origin.duration + delta, 0.2, maxDuration);
          setClip(clip.id, (current) => ({ ...current, duration: nextDuration }));
        }
      };
      const up = () => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
    },
    [assetsMap, setClip, total],
  );

  const scrub = useCallback(
    (event: React.PointerEvent<HTMLDivElement>) => {
      const rect = event.currentTarget.getBoundingClientRect();
      seek((event.clientX - rect.left) / ppsRef.current);
    },
    [seek],
  );

  const exportVideo = useCallback(async () => {
    const duration = projectDuration(project);
    if (duration <= 0) {
      setError("Add a clip to the timeline before exporting.");
      return;
    }
    setError(null);
    setPlaying(false);
    setExporting(true);
    setProgress(0);
    setExportUrl(null);

    const canvas = document.createElement("canvas");
    canvas.width = project.width;
    canvas.height = project.height;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      setExporting(false);
      setError("Canvas 2D is not available.");
      return;
    }

    const audioCtx = ensureAudio();
    let streamDest: MediaStreamAudioDestinationNode | null = null;
    if (audioCtx && masterRef.current) {
      try {
        streamDest = audioCtx.createMediaStreamDestination();
        masterRef.current.connect(streamDest);
      } catch {
        streamDest = null;
      }
    }

    const canvasStream = canvas.captureStream(project.fps);
    const tracks = [...canvasStream.getVideoTracks()];
    if (streamDest) tracks.push(...streamDest.stream.getAudioTracks());
    const stream = new MediaStream(tracks);
    const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9,opus")
      ? "video/webm;codecs=vp9,opus"
      : "video/webm";

    let recorder: MediaRecorder;
    try {
      recorder = new MediaRecorder(stream, {
        mimeType: mime,
        videoBitsPerSecond: 8_000_000,
      });
    } catch {
      stream.getTracks().forEach((track) => track.stop());
      setExporting(false);
      setError("This browser cannot record canvas video. Try Chrome or Edge.");
      return;
    }

    const chunks: Blob[] = [];
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunks.push(event.data);
    };
    const finished = new Promise<Blob>((resolve) => {
      recorder.onstop = () => resolve(new Blob(chunks, { type: "video/webm" }));
    });

    timeRef.current = 0;
    setTime(0);
    syncMedia(0, false);
    recorder.start(100);
    const wall = performance.now();

    await new Promise<void>((resolve) => {
      const tick = () => {
        const t = (performance.now() - wall) / 1000;
        if (t >= duration) {
          drawFrame(ctx, project, assetsMap, mediaRef.current, duration);
          resolve();
          return;
        }
        drawFrame(ctx, project, assetsMap, mediaRef.current, t);
        syncMedia(t, true);
        setProgress(t / duration);
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });

    recorder.stop();
    const blob = await finished;
    if (streamDest && masterRef.current) {
      try {
        masterRef.current.disconnect(streamDest);
      } catch {
        // already disconnected
      }
    }
    stream.getTracks().forEach((track) => track.stop());
    syncMedia(0, false);
    timeRef.current = 0;
    setTime(0);
    draw(0);

    const fixed = await fixWebmDuration(blob, duration * 1000, {
      logger: false,
    }).catch(() => blob);
    const url = URL.createObjectURL(fixed);
    setExportUrl(url);
    setProgress(1);
    setExporting(false);
    toast.success("Export ready");
  }, [assetsMap, draw, ensureAudio, project, syncMedia]);

  const runLipSync = useCallback(async () => {
    const videoClip =
      project.clips.find((clip) => clip.id === lipVideoId) ??
      project.clips.find(
        (clip) => clip.kind === "video" && assetsMap.get(clip.assetId ?? "")?.kind === "video",
      );
    const audioClip =
      project.clips.find((clip) => clip.id === lipAudioId) ??
      project.clips.find((clip) => clip.kind === "audio");
    const videoAsset = videoClip?.assetId ? assetsMap.get(videoClip.assetId) : undefined;
    const audioAsset = audioClip?.assetId ? assetsMap.get(audioClip.assetId) : undefined;
    if (!videoAsset || !audioAsset) {
      setLipMessage("Add a video clip and a voice track to the timeline first.");
      return;
    }
    setLipBusy(true);
    setLipMessage(null);
    try {
      const form = new FormData();
      form.append("video", videoAsset.file);
      form.append("audio", audioAsset.file);
      form.append("strength", String(lipStrength));
      const response = await fetch("/api/editor/lip-sync", {
        method: "POST",
        body: form,
      });
      if (!response.ok) {
        const data = (await response.json().catch(() => ({}))) as { error?: string };
        throw new Error(data.error || "Lip sync failed.");
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const file = new File([blob], `lipsync-${Date.now()}.mp4`, { type: "video/mp4" });
      const meta = await probe(url, "video");
      const asset: MediaAsset = {
        id: uid("asset"),
        name: file.name,
        kind: "video",
        url,
        file,
        duration: meta.duration,
        width: meta.width,
        height: meta.height,
      };
      setAssets((current) => [...current, asset]);
      const start = Math.max(
        0,
        ...project.clips.filter((clip) => clip.kind === "video").map((clip) => clipEnd(clip)),
      );
      const clip = makeAssetClip(asset, start);
      setProject((current) => ({ ...current, clips: [...current.clips, clip] }));
      setSelectedId(clip.id);
      setLipMessage(
        "Lip-synced clip added. Mouth motion follows speech loudness, not phonemes.",
      );
      toast.success("Lip-synced clip added");
    } catch (err) {
      const message = err instanceof Error ? err.message : "Lip sync failed.";
      setLipMessage(message);
      toast.error(message);
    } finally {
      setLipBusy(false);
    }
  }, [assetsMap, lipAudioId, lipStrength, lipVideoId, project.clips]);

  const setAspect = (key: AspectKey) => {
    setProject((current) => ({
      ...current,
      width: ASPECTS[key].width,
      height: ASPECTS[key].height,
    }));
  };

  const timelineWidth = Math.max(total * pps, 480);
  const ticks = Math.ceil(total);
  const currentAspect =
    (Object.keys(ASPECTS) as AspectKey[]).find(
      (key) =>
        ASPECTS[key].width === project.width && ASPECTS[key].height === project.height,
    ) ?? "16:9";

  return (
    <div className="flex flex-col gap-4">
      <div ref={hiddenRef} className="hidden" aria-hidden />

      <div className="surface-card flex flex-wrap items-center gap-3 rounded-2xl px-4 py-3">
        <div className="flex items-center gap-2">
          <span className="grid size-8 place-items-center rounded-lg bg-primary text-primary-foreground">
            <Layers className="size-4" aria-hidden />
          </span>
          <Input
            value={project.name}
            onChange={(event) =>
              setProject((current) => ({ ...current, name: event.target.value }))
            }
            className="h-8 w-40 border-0 bg-transparent px-1 text-sm font-semibold shadow-none focus-visible:ring-1 sm:w-56"
            aria-label="Project name"
          />
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <Select value={currentAspect} onValueChange={(value) => setAspect(value as AspectKey)}>
            <SelectTrigger className="h-8 w-40 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {(Object.keys(ASPECTS) as AspectKey[]).map((key) => (
                <SelectItem key={key} value={key}>
                  {ASPECTS[key].label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <span className="hidden text-xs text-muted-foreground sm:inline">
            {formatTime(total)} · {project.fps} fps
          </span>
          <Button size="sm" onClick={exportVideo} disabled={exporting}>
            {exporting ? (
              <Loader2 className="size-4 animate-spin" />
            ) : (
              <Download className="size-4" />
            )}
            Export
          </Button>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-[220px_minmax(0,1fr)_288px]">
        <aside className="surface-card flex flex-col gap-3 rounded-2xl p-3">
          <div className="grid grid-cols-4 gap-1 lg:grid-cols-2">
            {TOOLS.map(({ key, label, icon: Icon }) => (
              <button
                key={key}
                type="button"
                onClick={() => setTool(key)}
                className={cn(
                  "flex flex-col items-center gap-1 rounded-xl border border-transparent px-2 py-2 text-[11px] font-medium transition-colors lg:flex-row lg:justify-start lg:gap-2 lg:text-xs",
                  tool === key
                    ? "bg-primary/10 text-primary"
                    : "text-muted-foreground hover:bg-muted",
                )}
              >
                <Icon className="size-4" aria-hidden />
                {label}
              </button>
            ))}
          </div>

          <div className="min-h-0 flex-1 space-y-3 overflow-y-auto lg:max-h-[52vh]">
            {tool === "media" && (
              <>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={(event) => event.preventDefault()}
                  onDrop={(event) => {
                    event.preventDefault();
                    if (event.dataTransfer.files) void addFiles(event.dataTransfer.files);
                  }}
                  className="flex w-full flex-col items-center gap-2 rounded-xl border border-dashed border-border px-3 py-6 text-center transition-colors hover:border-primary/50 hover:bg-primary/5"
                >
                  <Upload className="size-5 text-muted-foreground" aria-hidden />
                  <span className="text-xs font-medium">Import media</span>
                  <span className="text-[11px] text-muted-foreground">
                    Video, image or audio
                  </span>
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="video/*,image/*,audio/*"
                  multiple
                  className="hidden"
                  onChange={(event) => {
                    if (event.target.files) void addFiles(event.target.files);
                    event.target.value = "";
                  }}
                />
                <div className="space-y-1.5">
                  {assets.length === 0 && (
                    <p className="px-1 py-2 text-[11px] leading-relaxed text-muted-foreground">
                      Imported clips land here. Click one to add it to the timeline.
                    </p>
                  )}
                  {assets.map((asset) => (
                    <button
                      key={asset.id}
                      type="button"
                      onClick={() => addAssetToTimeline(asset)}
                      className="flex w-full items-center gap-2 rounded-xl border border-[var(--glass-border)] bg-[var(--glass)] px-2 py-1.5 text-left backdrop-blur-md transition-colors hover:border-primary/40 hover:bg-primary/10"
                    >
                      <span className="grid size-7 shrink-0 place-items-center rounded-md bg-muted text-muted-foreground">
                        {asset.kind === "audio" ? (
                          <Music className="size-3.5" />
                        ) : asset.kind === "image" ? (
                          <ImageIcon className="size-3.5" />
                        ) : (
                          <Film className="size-3.5" />
                        )}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-xs font-medium">{asset.name}</span>
                        <span className="block text-[10px] text-muted-foreground">
                          {asset.duration ? `${asset.duration.toFixed(1)}s` : "—"}
                        </span>
                      </span>
                      <Plus className="size-3.5 shrink-0 text-muted-foreground" />
                    </button>
                  ))}
                </div>
              </>
            )}

            {tool === "text" && (
              <div className="space-y-1.5">
                {[
                  { key: "title", label: "Title", hint: "Large, centred" },
                  { key: "subtitle", label: "Subtitle", hint: "Medium, lower third" },
                  { key: "caption", label: "Caption", hint: "Small, bottom" },
                ].map((preset) => (
                  <button
                    key={preset.key}
                    type="button"
                    onClick={() => addText(preset.key as "title" | "subtitle" | "caption")}
                    className="flex w-full items-center justify-between rounded-xl border border-[var(--glass-border)] bg-[var(--glass)] px-3 py-2 text-left backdrop-blur-md transition-colors hover:border-primary/40 hover:bg-primary/10"
                  >
                    <span>
                      <span className="block text-xs font-medium">{preset.label}</span>
                      <span className="block text-[10px] text-muted-foreground">{preset.hint}</span>
                    </span>
                    <Plus className="size-3.5 text-muted-foreground" />
                  </button>
                ))}
                <p className="px-1 pt-2 text-[11px] leading-relaxed text-muted-foreground">
                  Text is added at the playhead. Edit it in the inspector.
                </p>
              </div>
            )}

            {tool === "audio" && (
              <div className="space-y-2">
                <Button
                  variant="outline"
                  size="sm"
                  className="w-full justify-start"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <Upload className="size-4" />
                  Import audio
                </Button>
                {assets.filter((asset) => asset.kind === "audio").length === 0 && (
                  <p className="px-1 text-[11px] leading-relaxed text-muted-foreground">
                    Import a voice track or music, then add it to the audio lane.
                  </p>
                )}
                {assets
                  .filter((asset) => asset.kind === "audio")
                  .map((asset) => (
                    <button
                      key={asset.id}
                      type="button"
                      onClick={() => addAssetToTimeline(asset)}
                      className="flex w-full items-center gap-2 rounded-xl border border-[var(--glass-border)] bg-[var(--glass)] px-2 py-1.5 text-left backdrop-blur-md hover:border-primary/40"
                    >
                      <Music className="size-3.5 text-muted-foreground" />
                      <span className="min-w-0 flex-1 truncate text-xs">{asset.name}</span>
                      <Plus className="size-3.5 text-muted-foreground" />
                    </button>
                  ))}
              </div>
            )}

            {tool === "lipsync" && (
              <div className="space-y-3">
                <p className="text-[11px] leading-relaxed text-muted-foreground">
                  Pick a face clip and a voice track. HONEY stretches the mouth region in
                  step with speech loudness, then adds the result to the timeline.
                </p>
                <div className="space-y-1.5">
                  <Label className="text-xs">Face clip</Label>
                  <Select value={lipVideoId} onValueChange={setLipVideoId}>
                    <SelectTrigger className="h-8 text-xs">
                      <SelectValue placeholder="Choose a video clip" />
                    </SelectTrigger>
                    <SelectContent>
                      {project.clips
                        .filter(
                          (clip) =>
                            clip.kind === "video" &&
                            assetsMap.get(clip.assetId ?? "")?.kind === "video",
                        )
                        .map((clip) => (
                          <SelectItem key={clip.id} value={clip.id}>
                            {clip.name}
                          </SelectItem>
                        ))}
                    </SelectContent>
                  </Select>
                </div>
                <div className="space-y-1.5">
                  <Label className="text-xs">Voice track</Label>
                  <Select value={lipAudioId} onValueChange={setLipAudioId}>
                    <SelectTrigger className="h-8 text-xs">
                      <SelectValue placeholder="Choose an audio clip" />
                    </SelectTrigger>
                    <SelectContent>
                      {project.clips
                        .filter((clip) => clip.kind === "audio")
                        .map((clip) => (
                          <SelectItem key={clip.id} value={clip.id}>
                            {clip.name}
                          </SelectItem>
                        ))}
                    </SelectContent>
                  </Select>
                </div>
                <SliderRow
                  label="Mouth strength"
                  value={lipStrength}
                  min={0.05}
                  max={0.9}
                  onChange={setLipStrength}
                />
                <Button
                  size="sm"
                  className="w-full"
                  onClick={runLipSync}
                  disabled={lipBusy}
                >
                  {lipBusy ? (
                    <Loader2 className="size-4 animate-spin" />
                  ) : (
                    <Wand2 className="size-4" />
                  )}
                  Sync lips
                </Button>
                {lipMessage && (
                  <p className="rounded-lg bg-muted px-2 py-1.5 text-[11px] leading-relaxed text-muted-foreground">
                    {lipMessage}
                  </p>
                )}
              </div>
            )}
          </div>
        </aside>

        <div className="flex flex-col gap-3">
          <div className="surface-card overflow-hidden rounded-2xl p-3">
            <div
              className="stage relative mx-auto flex w-full items-center justify-center overflow-hidden rounded-xl"
              style={{ aspectRatio: `${project.width} / ${project.height}`, maxHeight: "56vh" }}
            >
              <canvas ref={canvasRef} className="h-full w-full object-contain" />
              {project.clips.length === 0 && (
                <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 text-center text-white/60">
                  <Film className="size-8" />
                  <p className="text-sm text-white/80">Import a clip to begin</p>
                </div>
              )}
              {exporting && (
                <div className="absolute inset-x-0 bottom-0 space-y-1 bg-black/60 p-3">
                  <Progress value={Math.round(progress * 100)} />
                  <p className="text-center text-[11px] text-white/80">
                    Rendering {Math.round(progress * 100)}% — keep this tab visible
                  </p>
                </div>
              )}
            </div>

            <div className="mt-3 flex items-center gap-2">
              <Button variant="ghost" size="icon" className="size-8" onClick={() => seek(0)}>
                <ChevronLeft className="size-4" />
              </Button>
              <Button
                size="icon"
                className="size-9 rounded-full"
                onClick={togglePlay}
                aria-label={playing ? "Pause" : "Play"}
              >
                {playing ? <Pause className="size-4" /> : <Play className="size-4" />}
              </Button>
              <Button
                variant="ghost"
                size="icon"
                className="size-8"
                onClick={() => seek(total)}
              >
                <ChevronRight className="size-4" />
              </Button>
              <span className="ml-1 text-xs tabular-nums text-muted-foreground">
                {formatTime(time)} / {formatTime(total)}
              </span>
              <div className="ml-auto flex items-center gap-1">
                <Button
                  variant="ghost"
                  size="icon"
                  className="size-7"
                  onClick={() => setPps((value) => clamp(value - 16, 24, 200))}
                >
                  <ZoomOut className="size-3.5" />
                </Button>
                <Button
                  variant="ghost"
                  size="icon"
                  className="size-7"
                  onClick={() => setPps((value) => clamp(value + 16, 24, 200))}
                >
                  <ZoomIn className="size-3.5" />
                </Button>
              </div>
            </div>
          </div>

          {exportUrl && (
            <div className="surface-raised flex flex-wrap items-center justify-between gap-3 rounded-xl p-3">
              <span className="flex items-center gap-2 text-xs text-muted-foreground">
                <Check className="size-4 text-emerald-500" />
                {project.name.replace(/\s+/g, "-").toLowerCase()}.webm
              </span>
              <div className="flex gap-2">
                <Button asChild size="sm">
                  <a
                    href={exportUrl}
                    download={`${project.name.replace(/\s+/g, "-").toLowerCase()}.webm`}
                  >
                    <Download className="size-4" />
                    Download
                  </a>
                </Button>
                <Button variant="outline" size="sm" asChild>
                  <a href={exportUrl} target="_blank" rel="noreferrer">
                    Open
                  </a>
                </Button>
              </div>
            </div>
          )}

          {error && (
            <div className="flex items-start gap-2 rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
              <TriangleAlert className="mt-0.5 size-4 shrink-0" />
              <p>{error}</p>
            </div>
          )}
        </div>

        <aside className="surface-card flex flex-col gap-3 rounded-2xl p-3">
          <div className="flex items-center gap-2">
            <Settings2 className="size-4 text-muted-foreground" />
            <h2 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Inspector
            </h2>
          </div>

          {!selected ? (
            <p className="rounded-lg bg-muted px-3 py-6 text-center text-[11px] leading-relaxed text-muted-foreground">
              Select a clip on the timeline to edit its transform, crop, filters and audio.
            </p>
          ) : (
            <div className="space-y-4">
              <div className="space-y-1">
                <Input
                  value={selected.name}
                  onChange={(event) =>
                    setClip(selected.id, (clip) => ({ ...clip, name: event.target.value }))
                  }
                  className="h-8 text-xs"
                  aria-label="Clip name"
                />
                <div className="flex items-center justify-between text-[10px] text-muted-foreground">
                  <span className="capitalize">{selected.kind}</span>
                  <span className="tabular-nums">
                    {formatTime(selected.start)} · {selected.duration.toFixed(2)}s
                  </span>
                </div>
              </div>

              <div className="flex gap-1.5">
                <Button variant="outline" size="sm" className="flex-1" onClick={splitClip}>
                  <Scissors className="size-3.5" />
                  Split
                </Button>
                <Button variant="outline" size="sm" className="flex-1" onClick={duplicateClip}>
                  <Layers className="size-3.5" />
                  Copy
                </Button>
                <Button
                  variant="outline"
                  size="icon"
                  className="size-8 shrink-0 text-destructive"
                  onClick={() => removeClip(selected.id)}
                  aria-label="Delete clip"
                >
                  <Trash2 className="size-3.5" />
                </Button>
              </div>

              {selected.kind === "text" ? (
                <Section title="Text" icon={Type}>
                  <Textarea
                    value={selected.text}
                    onChange={(event) =>
                      setClip(selected.id, (clip) => ({ ...clip, text: event.target.value }))
                    }
                    rows={3}
                    className="resize-none text-xs"
                  />
                  <SliderRow
                    label="Size"
                    value={selected.fontSize}
                    min={0.02}
                    max={0.2}
                    onChange={(value) =>
                      setClip(selected.id, (clip) => ({ ...clip, fontSize: value }))
                    }
                  />
                  <div className="flex items-center justify-between gap-2">
                    <Label className="text-xs text-muted-foreground">Colour</Label>
                    <input
                      type="color"
                      value={selected.color}
                      onChange={(event) =>
                        setClip(selected.id, (clip) => ({ ...clip, color: event.target.value }))
                      }
                      className="h-7 w-12 cursor-pointer rounded border border-border bg-transparent"
                    />
                  </div>
                  <div className="flex items-center justify-between">
                    <Label className="text-xs font-normal text-muted-foreground">Bold</Label>
                    <Switch
                      checked={selected.bold}
                      onCheckedChange={(checked) =>
                        setClip(selected.id, (clip) => ({ ...clip, bold: checked }))
                      }
                    />
                  </div>
                </Section>
              ) : (
                <>
                  <Section title="Transform" icon={Crop}>
                    <SliderRow
                      label="Scale"
                      value={selected.scale}
                      min={0.2}
                      max={3}
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({ ...clip, scale: value }))
                      }
                    />
                    <SliderRow
                      label="Position X"
                      value={selected.x}
                      min={-0.5}
                      max={0.5}
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({ ...clip, x: value }))
                      }
                    />
                    <SliderRow
                      label="Position Y"
                      value={selected.y}
                      min={-0.5}
                      max={0.5}
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({ ...clip, y: value }))
                      }
                    />
                    <SliderRow
                      label="Rotation"
                      value={selected.rotation}
                      min={-180}
                      max={180}
                      step={1}
                      suffix="°"
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({ ...clip, rotation: value }))
                      }
                    />
                    <SliderRow
                      label="Opacity"
                      value={selected.opacity}
                      min={0}
                      max={1}
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({ ...clip, opacity: value }))
                      }
                    />
                    <div className="flex items-center justify-between">
                      <Label className="text-xs font-normal text-muted-foreground">
                        Fill frame
                      </Label>
                      <Switch
                        checked={selected.fit === "cover"}
                        onCheckedChange={(checked) =>
                          setClip(selected.id, (clip) => ({
                            ...clip,
                            fit: checked ? "cover" : "contain",
                          }))
                        }
                      />
                    </div>
                  </Section>

                  <Section title="Crop" icon={Crop}>
                    {(["top", "right", "bottom", "left"] as const).map((side) => (
                      <SliderRow
                        key={side}
                        label={side[0].toUpperCase() + side.slice(1)}
                        value={selected.crop[side]}
                        min={0}
                        max={0.45}
                        onChange={(value) =>
                          setClip(selected.id, (clip) => ({
                            ...clip,
                            crop: { ...clip.crop, [side]: value },
                          }))
                        }
                      />
                    ))}
                  </Section>

                  <Section title="Filters" icon={Sparkles}>
                    <SliderRow
                      label="Brightness"
                      value={selected.filter.brightness}
                      min={0.2}
                      max={2}
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({
                          ...clip,
                          filter: { ...clip.filter, brightness: value },
                        }))
                      }
                    />
                    <SliderRow
                      label="Contrast"
                      value={selected.filter.contrast}
                      min={0.2}
                      max={2}
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({
                          ...clip,
                          filter: { ...clip.filter, contrast: value },
                        }))
                      }
                    />
                    <SliderRow
                      label="Saturation"
                      value={selected.filter.saturation}
                      min={0}
                      max={2}
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({
                          ...clip,
                          filter: { ...clip.filter, saturation: value },
                        }))
                      }
                    />
                    <SliderRow
                      label="Blur"
                      value={selected.filter.blur}
                      min={0}
                      max={20}
                      step={1}
                      suffix="px"
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({
                          ...clip,
                          filter: { ...clip.filter, blur: value },
                        }))
                      }
                    />
                  </Section>

                  <Section title="Timing & audio" icon={AudioLines}>
                    <SliderRow
                      label="Volume"
                      value={selected.volume}
                      min={0}
                      max={1}
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({ ...clip, volume: value }))
                      }
                    />
                    <SliderRow
                      label="Speed"
                      value={selected.speed}
                      min={0.25}
                      max={4}
                      step={0.05}
                      suffix="×"
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({ ...clip, speed: value }))
                      }
                    />
                    <SliderRow
                      label="Start"
                      value={selected.start}
                      min={0}
                      max={Math.max(total, selected.start + 1)}
                      step={0.05}
                      suffix="s"
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({ ...clip, start: value }))
                      }
                    />
                    <SliderRow
                      label="Duration"
                      value={selected.duration}
                      min={0.2}
                      max={Math.max(total, selected.duration)}
                      step={0.05}
                      suffix="s"
                      onChange={(value) =>
                        setClip(selected.id, (clip) => ({ ...clip, duration: value }))
                      }
                    />
                  </Section>
                </>
              )}
            </div>
          )}
        </aside>
      </div>

      <div className="surface-card rounded-2xl p-3">
        <div className="mb-2 flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            Timeline
          </span>
          <div className="ml-auto flex items-center gap-1.5">
            <Button variant="outline" size="sm" onClick={splitClip} disabled={!selected}>
              <Scissors className="size-3.5" />
              Split
            </Button>
            <Button
              variant="outline"
              size="icon"
              className="size-8 text-destructive"
              onClick={() => selectedId && removeClip(selectedId)}
              disabled={!selectedId}
              aria-label="Delete clip"
            >
              <Trash2 className="size-3.5" />
            </Button>
          </div>
        </div>

        <div className="overflow-x-auto pb-1">
          <div className="relative" style={{ width: 72 + timelineWidth, minWidth: "100%" }}>
            <div className="flex h-6 items-stretch">
              <div className="w-[72px] shrink-0" />
              <div
                className="relative flex-1 cursor-pointer select-none border-b border-border"
                onPointerDown={scrub}
              >
                {Array.from({ length: ticks + 1 }, (_, index) => (
                  <div
                    key={index}
                    className="absolute top-0 h-full border-l border-border/70"
                    style={{ left: index * pps }}
                  >
                    <span className="absolute left-1 top-0.5 text-[10px] tabular-nums text-muted-foreground">
                      {index % (pps < 48 ? 5 : 2) === 0 ? `${index}s` : ""}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            {TRACKS.map((track) => (
              <div key={track.kind} className="flex items-stretch border-b border-border/60">
                <div className="flex w-[72px] shrink-0 items-center gap-1.5 px-2 text-[11px] font-medium text-muted-foreground">
                  <span className={cn("size-1.5 rounded-full", track.color.split(" ")[0])} />
                  {track.label}
                </div>
                <div
                  className="relative h-14 flex-1"
                  onPointerDown={scrub}
                >
                  {project.clips
                    .filter((clip) => clip.kind === track.kind)
                    .map((clip) => (
                      <div
                        key={clip.id}
                        onPointerDown={(event) => beginDrag(event, clip, "move")}
                        className={cn(
                          "absolute top-1.5 flex h-11 items-center overflow-hidden rounded-md border px-2 text-[11px] font-medium text-white shadow-sm",
                          track.color,
                          selectedId === clip.id && "ring-2 ring-primary ring-offset-1",
                        )}
                        style={{
                          left: clip.start * pps,
                          width: Math.max(clip.duration * pps, 14),
                        }}
                      >
                        <span
                          className="absolute left-0 top-0 h-full w-2 cursor-ew-resize bg-black/20"
                          onPointerDown={(event) => beginDrag(event, clip, "left")}
                        />
                        <span className="truncate px-2">{clip.name}</span>
                        <span
                          className="absolute right-0 top-0 h-full w-2 cursor-ew-resize bg-black/20"
                          onPointerDown={(event) => beginDrag(event, clip, "right")}
                        />
                      </div>
                    ))}
                </div>
              </div>
            ))}

            <div
              className="pointer-events-none absolute bottom-0 top-0 z-20 w-px bg-primary"
              style={{ left: 72 + time * pps }}
            >
              <span className="absolute -left-1.5 top-0 size-3 rounded-full bg-primary" />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
