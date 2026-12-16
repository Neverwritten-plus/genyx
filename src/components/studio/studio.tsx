"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import fixWebmDuration from "fix-webm-duration";
import {
  ArrowLeft,
  Download,
  Loader2,
  Redo2,
  Sparkles,
  Undo2,
} from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  ASPECTS,
  type AspectKey,
  clamp,
  drawFrame,
  projectDuration,
} from "@/lib/editor";
import { cn } from "@/lib/utils";

import { Inspector } from "./inspector";
import { useMediaEngine } from "./media-engine";
import { StudioPanel, TAB_ICONS } from "./panels";
import { PreviewStage } from "./preview-stage";
import { STUDIO_TABS, StudioProvider, useStudio } from "./studio-context";
import { Timeline } from "./timeline";

/* ------------------------------------------------------------------ */
/* Top bar                                                             */
/* ------------------------------------------------------------------ */

function TopBar({
  onExit,
  onExport,
  exporting,
  canExport,
}: {
  onExit?: () => void;
  onExport: () => void;
  exporting: boolean;
  canExport: boolean;
}) {
  const {
    project,
    canUndo,
    canRedo,
    undo,
    redo,
    renameProject,
    newProject,
    setAspect,
  } = useStudio();
  const [name, setName] = useState(project.name);

  useEffect(() => {
    setName(project.name);
  }, [project.name]);

  const commitName = () => {
    const trimmed = name.trim() || "Untitled project";
    setName(trimmed);
    if (trimmed !== project.name) renameProject(trimmed);
  };

  return (
    <header className="flex h-14 shrink-0 items-center gap-2 border-b border-white/10 bg-[#0e0e13] px-3">
      {onExit && (
        <Button
          variant="ghost"
          size="icon"
          onClick={onExit}
          className="size-8 text-white/60 hover:bg-white/10 hover:text-white"
          aria-label="Back to the home page"
        >
          <ArrowLeft className="size-4" />
        </Button>
      )}

      <div className="flex items-center gap-2">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src="/honey-mark.png"
          alt="HONEY"
          className="size-7 rounded-lg ring-1 ring-white/10"
        />
        <span className="text-sm font-semibold tracking-tight text-white">
          HONEY Studio
        </span>
      </div>

      <span className="mx-1 h-5 w-px bg-white/10" />

      <input
        value={name}
        onChange={(event) => setName(event.target.value)}
        onBlur={commitName}
        onKeyDown={(event) => {
          if (event.key === "Enter") event.currentTarget.blur();
        }}
        className="w-44 rounded-lg bg-white/[0.04] px-2.5 py-1.5 text-xs text-white/85 outline-none transition focus:bg-white/[0.08]"
        aria-label="Project name"
      />

      <div className="ml-2 hidden items-center gap-1 rounded-lg bg-white/5 p-0.5 md:flex">
        {(Object.keys(ASPECTS) as AspectKey[]).map((key) => (
          <button
            key={key}
            type="button"
            onClick={() => setAspect(key)}
            className={cn(
              "rounded-md px-2 py-1 text-[11px] font-medium transition",
              project.width === ASPECTS[key].width
                ? "bg-white/15 text-white"
                : "text-white/50 hover:text-white",
            )}
          >
            {key}
          </button>
        ))}
      </div>

      <div className="ml-auto flex items-center gap-1.5">
        <Button
          variant="ghost"
          size="icon"
          onClick={undo}
          disabled={!canUndo}
          className="size-8 text-white/60 hover:bg-white/10 hover:text-white disabled:opacity-30"
          aria-label="Undo"
        >
          <Undo2 className="size-4" />
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={redo}
          disabled={!canRedo}
          className="size-8 text-white/60 hover:bg-white/10 hover:text-white disabled:opacity-30"
          aria-label="Redo"
        >
          <Redo2 className="size-4" />
        </Button>
        <Button
          variant="outline"
          onClick={newProject}
          className="h-8 border-white/15 bg-white/[0.03] px-3 text-[11px] text-white/80 hover:bg-white/10 hover:text-white"
        >
          New
        </Button>
        <Button
          onClick={onExport}
          disabled={!canExport || exporting}
          className="h-8 rounded-full bg-[#22d3ee] px-4 text-[11px] font-semibold text-black hover:bg-[#22d3ee]/90"
        >
          {exporting ? (
            <Loader2 className="size-3.5 animate-spin" />
          ) : (
            <Download className="size-3.5" />
          )}
          Export
        </Button>
      </div>
    </header>
  );
}

/* ------------------------------------------------------------------ */
/* Left rail                                                           */
/* ------------------------------------------------------------------ */

function Rail() {
  const { tab, setTab } = useStudio();

  return (
    <nav
      aria-label="Studio tools"
      className="flex w-[84px] shrink-0 flex-col items-center gap-1 border-r border-white/10 bg-[#0c0c11] py-3"
    >
      {STUDIO_TABS.map((entry) => {
        const Icon = TAB_ICONS[entry.key] ?? Sparkles;
        const active = tab === entry.key;
        return (
          <button
            key={entry.key}
            type="button"
            onClick={() => setTab(entry.key)}
            aria-current={active ? "page" : undefined}
            className={cn(
              "flex w-full flex-col items-center gap-1 rounded-xl px-1 py-2.5 text-[10px] font-medium transition",
              active
                ? "bg-white/10 text-white"
                : "text-white/45 hover:bg-white/5 hover:text-white/80",
            )}
          >
            <Icon
              className={cn("size-5", active && "text-[#22d3ee]")}
              aria-hidden
            />
            {entry.label}
          </button>
        );
      })}
    </nav>
  );
}

/* ------------------------------------------------------------------ */
/* Export                                                              */
/* ------------------------------------------------------------------ */

function ExportOverlay({
  progress,
  url,
  onClose,
}: {
  progress: number;
  url: string | null;
  onClose: () => void;
}) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-6">
      <div className="w-full max-w-md space-y-4 rounded-2xl border border-white/10 bg-[#12121a] p-5 text-white shadow-2xl">
        <div className="flex items-center gap-2">
          <Sparkles className="size-4 text-[#22d3ee]" />
          <h2 className="text-sm font-semibold">Export</h2>
        </div>

        {!url ? (
          <>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-[#22d3ee] transition-[width]"
                style={{ width: `${Math.round(progress * 100)}%` }}
              />
            </div>
            <p className="text-[11px] text-white/50">
              Rendering every frame in real time — keep this tab in front.
            </p>
          </>
        ) : (
          <>
            <video
              src={url}
              controls
              className="w-full rounded-xl bg-black"
            />
            <div className="flex items-center gap-2">
              <Button
                asChild
                className="h-9 flex-1 bg-[#22d3ee] text-black hover:bg-[#22d3ee]/90"
              >
                <a href={url} download="honey-studio.webm">
                  <Download className="size-4" />
                  Download
                </a>
              </Button>
              <Button
                variant="outline"
                onClick={onClose}
                className="h-9 border-white/15 bg-white/[0.03] text-white/80 hover:bg-white/10 hover:text-white"
              >
                Close
              </Button>
            </div>
            <p className="text-[10px] text-white/40">
              The export is a WebM file rendered by your browser. No upload
              happens.
            </p>
          </>
        )}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Shell                                                               */
/* ------------------------------------------------------------------ */

function StudioShell({ onExit }: { onExit?: () => void }) {
  const {
    project,
    assets,
    assetsMap,
    clips,
    mediaRef,
    duration,
    time,
    playing,
    seek,
    setPlaying,
    selectedId,
    removeClip,
    duplicateClip,
    splitAtPlayhead,
    undo,
    redo,
  } = useStudio();

  const engine = useMediaEngine(project, assets, assetsMap, mediaRef);
  const [exporting, setExporting] = useState(false);
  const [progress, setProgress] = useState(0);
  const [exportUrl, setExportUrl] = useState<string | null>(null);
  const timeRef = useRef(time);
  timeRef.current = time;

  /* ---------------------------------------------------------------- */
  /* Export                                                            */
  /* ---------------------------------------------------------------- */

  const exportVideo = useCallback(async () => {
    const total = projectDuration(project);
    if (total <= 0) {
      toast.error("Add a clip to the timeline before exporting.");
      return;
    }

    setExporting(true);
    setProgress(0);
    setExportUrl(null);
    setPlaying(false);
    engine.pauseAll();

    const canvas = document.createElement("canvas");
    canvas.width = project.width;
    canvas.height = project.height;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      setExporting(false);
      toast.error("Canvas 2D is not available.");
      return;
    }

    const audioCtx = engine.ensureAudio();
    const master = engine.getMaster();
    let destination: MediaStreamAudioDestinationNode | null = null;
    if (audioCtx && master) {
      try {
        destination = audioCtx.createMediaStreamDestination();
        master.connect(destination);
      } catch {
        destination = null;
      }
    }

    const canvasStream = canvas.captureStream(project.fps);
    const tracks = [...canvasStream.getVideoTracks()];
    if (destination) tracks.push(...destination.stream.getAudioTracks());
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
      toast.error("This browser cannot record canvas video. Try Chrome or Edge.");
      return;
    }

    const chunks: Blob[] = [];
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunks.push(event.data);
    };
    const finished = new Promise<Blob>((resolve) => {
      recorder.onstop = () => resolve(new Blob(chunks, { type: "video/webm" }));
    });

    recorder.start(100);
    const wall = performance.now();

    await new Promise<void>((resolve) => {
      const tick = () => {
        const t = (performance.now() - wall) / 1000;
        if (t >= total) {
          drawFrame(ctx, project, assetsMap, mediaRef.current, total);
          engine.syncMedia(total, false);
          resolve();
          return;
        }
        drawFrame(ctx, project, assetsMap, mediaRef.current, t);
        engine.syncMedia(t, true);
        setProgress(t / total);
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });

    recorder.stop();
    const blob = await finished;

    if (destination && master) {
      try {
        master.disconnect(destination);
      } catch {
        // already disconnected
      }
    }
    stream.getTracks().forEach((track) => track.stop());
    engine.pauseAll();
    seek(0);

    const fixed = await fixWebmDuration(blob, total * 1000, { logger: false }).catch(
      () => blob,
    );
    const url = URL.createObjectURL(fixed);
    setExportUrl(url);
    setProgress(1);
    setExporting(false);
    toast.success("Export ready");
  }, [assetsMap, engine, mediaRef, project, seek, setPlaying]);

  /* ---------------------------------------------------------------- */
  /* Shortcuts                                                         */
  /* ---------------------------------------------------------------- */

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && /INPUT|TEXTAREA|SELECT/.test(target.tagName)) return;
      if (event.metaKey || event.ctrlKey) {
        if (event.key.toLowerCase() === "z") {
          event.preventDefault();
          if (event.shiftKey) redo();
          else undo();
        }
        return;
      }
      if (event.code === "Space") {
        event.preventDefault();
        engine.ensureAudio();
        setPlaying(!playing);
        return;
      }
      if (event.key === "Delete" || event.key === "Backspace") {
        if (!selectedId) return;
        event.preventDefault();
        removeClip(selectedId);
        return;
      }
      if (event.key.toLowerCase() === "s" && selectedId) {
        event.preventDefault();
        splitAtPlayhead();
        return;
      }
      if (event.key.toLowerCase() === "d" && selectedId) {
        event.preventDefault();
        duplicateClip(selectedId);
        return;
      }
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        const step = (event.key === "ArrowRight" ? 1 : -1) / project.fps;
        seek(clamp(timeRef.current + step, 0, duration));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [
    duration,
    duplicateClip,
    engine,
    playing,
    project.fps,
    redo,
    removeClip,
    seek,
    selectedId,
    setPlaying,
    splitAtPlayhead,
    undo,
  ]);

  const clipCount = clips.length;

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#0b0b0f] text-white">
      <TopBar
        onExit={onExit}
        onExport={() => void exportVideo()}
        exporting={exporting}
        canExport={clipCount > 0}
      />

      <div className="flex min-h-0 flex-1">
        <Rail />
        <StudioPanel />

        <div className="flex min-w-0 flex-1 flex-col">
          <PreviewStage engine={engine} />
          <Timeline />
        </div>

        <Inspector />
      </div>

      {(exporting || exportUrl) && (
        <ExportOverlay
          progress={progress}
          url={exportUrl}
          onClose={() => {
            setExportUrl(null);
            setProgress(0);
          }}
        />
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */

export function Studio({ onExit }: { onExit?: () => void }) {
  return (
    <StudioProvider>
      <StudioShell onExit={onExit} />
    </StudioProvider>
  );
}
