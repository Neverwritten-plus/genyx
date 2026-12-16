"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Expand,
  Maximize2,
  Pause,
  Play,
  Repeat,
  SkipBack,
  SkipForward,
  StepBack,
  StepForward,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  ASPECTS,
  type AspectKey,
  clamp,
  drawFrame,
  formatTime,
} from "@/lib/editor";
import { cn } from "@/lib/utils";

import type { MediaEngine } from "./media-engine";
import { useStudio } from "./studio-context";

const ASPECT_KEYS = Object.keys(ASPECTS) as AspectKey[];

export function PreviewStage({ engine }: { engine: MediaEngine }) {
  const {
    project,
    assetsMap,
    clips,
    time,
    duration,
    playing,
    mediaRef,
    seek,
    setPlaying,
    setAspect,
  } = useStudio();

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const rafRef = useRef(0);
  const timeRef = useRef(time);
  const [fit, setFit] = useState(1);
  const [loop, setLoop] = useState(true);

  timeRef.current = time;

  /* ---------------------------------------------------------------- */
  /* Rendering                                                         */
  /* ---------------------------------------------------------------- */

  const paint = useCallback(
    (at: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      drawFrame(ctx, project, assetsMap, mediaRef.current, at);
    },
    [assetsMap, mediaRef, project],
  );

  useEffect(() => {
    paint(time);
  }, [paint, time]);

  /* ---------------------------------------------------------------- */
  /* Playback                                                          */
  /* ---------------------------------------------------------------- */

  useEffect(() => {
    if (!playing) {
      cancelAnimationFrame(rafRef.current);
      return;
    }
    let last = performance.now();
    const tick = (now: number) => {
      const delta = (now - last) / 1000;
      last = now;
      const next = timeRef.current + delta;
      if (next >= duration) {
        if (loop) {
          timeRef.current = 0;
          seek(0);
        } else {
          timeRef.current = duration;
          seek(duration);
          setPlaying(false);
          return;
        }
      } else {
        timeRef.current = next;
        seek(next);
      }
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafRef.current);
  }, [duration, loop, playing, seek, setPlaying]);

  // Keep the media elements in step with the playhead.
  useEffect(() => {
    engine.syncMedia(time, playing);
  }, [engine, playing, time]);

  /* ---------------------------------------------------------------- */
  /* Fit the stage to the window                                        */
  /* ---------------------------------------------------------------- */

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const measure = () => {
      const box = stage.getBoundingClientRect();
      const ratio = project.width / project.height;
      const widthFit = box.width / project.width;
      const heightFit = box.height / project.height;
      setFit(Math.min(widthFit, heightFit));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(stage);
    return () => observer.disconnect();
  }, [project.height, project.width]);

  const step = useCallback(
    (frames: number) => {
      setPlaying(false);
      seek(clamp(timeRef.current + frames / project.fps, 0, duration));
    },
    [duration, project.fps, seek, setPlaying],
  );

  const togglePlay = useCallback(() => {
    if (!playing && timeRef.current >= duration - 0.02) {
      seek(0);
    }
    engine.ensureAudio();
    setPlaying(!playing);
  }, [duration, engine, playing, seek, setPlaying]);

  const fullscreen = useCallback(() => {
    const stage = stageRef.current;
    if (!stage) return;
    if (document.fullscreenElement) {
      void document.exitFullscreen();
      return;
    }
    void stage.requestFullscreen?.();
  }, []);

  const stageWidth = useMemo(
    () => Math.max(120, project.width * fit),
    [fit, project.width],
  );
  const stageHeight = useMemo(
    () => Math.max(80, project.height * fit),
    [fit, project.height],
  );

  return (
    <section className="flex min-h-0 flex-1 flex-col bg-[#0b0b0f]">
      <div
        ref={stageRef}
        className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden bg-[radial-gradient(circle_at_50%_0%,rgba(120,90,255,0.16),transparent_60%)]"
      >
        <div
          className="relative shadow-[0_30px_80px_-30px_rgba(0,0,0,0.9)] ring-1 ring-white/10"
          style={{ width: stageWidth, height: stageHeight }}
        >
          <canvas
            ref={canvasRef}
            width={project.width}
            height={project.height}
            className="size-full rounded-[2px] bg-black"
          />
          {clips.length === 0 && (
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 text-center">
              <p className="text-sm font-medium text-white/70">
                Your canvas is empty
              </p>
              <p className="max-w-[18rem] text-xs text-white/40">
                Drop a clip, or let the AI write one for you.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Transport */}
      <div className="flex items-center gap-3 border-t border-white/10 bg-[#111116] px-4 py-2 text-white">
        <div className="flex items-center gap-1">
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon"
                className="size-8 text-white/70 hover:bg-white/10 hover:text-white"
                onClick={() => seek(0)}
                aria-label="Go to the start"
              >
                <SkipBack className="size-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent>Go to start</TooltipContent>
          </Tooltip>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon"
                className="size-8 text-white/70 hover:bg-white/10 hover:text-white"
                onClick={() => step(-1)}
                aria-label="Previous frame"
              >
                <StepBack className="size-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent>Previous frame</TooltipContent>
          </Tooltip>
          <Button
            size="icon"
            onClick={togglePlay}
            aria-label={playing ? "Pause" : "Play"}
            className="size-9 rounded-full bg-white text-black hover:bg-white/90"
          >
            {playing ? (
              <Pause className="size-4 fill-black" />
            ) : (
              <Play className="size-4 fill-black" />
            )}
          </Button>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon"
                className="size-8 text-white/70 hover:bg-white/10 hover:text-white"
                onClick={() => step(1)}
                aria-label="Next frame"
              >
                <StepForward className="size-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent>Next frame</TooltipContent>
          </Tooltip>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon"
                className="size-8 text-white/70 hover:bg-white/10 hover:text-white"
                onClick={() => setLoop((current) => !current)}
                aria-label="Loop the timeline"
              >
                <Repeat
                  className={cn("size-4", loop && "text-[#22d3ee]")}
                />
              </Button>
            </TooltipTrigger>
            <TooltipContent>Loop</TooltipContent>
          </Tooltip>
        </div>

        <div className="font-mono text-xs tabular-nums text-white/70">
          <span className="text-white">{formatTime(time)}</span>
          <span className="text-white/40"> / {formatTime(duration)}</span>
        </div>

        <div className="ml-auto flex items-center gap-2">
          <div className="flex items-center gap-1 rounded-lg bg-white/5 p-0.5">
            {ASPECT_KEYS.map((key) => (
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
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon"
                className="size-8 text-white/70 hover:bg-white/10 hover:text-white"
                onClick={fullscreen}
                aria-label="Fullscreen"
              >
                <Maximize2 className="size-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent>Fullscreen</TooltipContent>
          </Tooltip>
        </div>
      </div>
    </section>
  );
}
