"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Copy,
  Magnet,
  Minus,
  Music4,
  Plus,
  Redo2,
  Scissors,
  Trash2,
  Type,
  Video,
  Undo2,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  type Clip,
  type ClipKind,
  clipEnd,
  formatTime,
} from "@/lib/editor";
import { cn } from "@/lib/utils";
import { toast } from "sonner";

import { useStudio } from "./studio-context";

type DragMode = "move" | "trim-start" | "trim-end";

type DragState = {
  id: string;
  mode: DragMode;
  originX: number;
  originStart: number;
  originDuration: number;
  delta: number;
};

const TRACKS: { kind: ClipKind; label: string; icon: typeof Video }[] = [
  { kind: "video", label: "Media", icon: Video },
  { kind: "text", label: "Text", icon: Type },
  { kind: "audio", label: "Audio", icon: Music4 },
];

const LANE_HEIGHT = 46;
const HEADER_WIDTH = 132;

function lanesFor(clips: Clip[]) {
  const lanes: Record<ClipKind, number[]> = { video: [], text: [], audio: [] };
  const laneOf = new Map<string, number>();

  for (const kind of ["video", "text", "audio"] as ClipKind[]) {
    const sorted = clips
      .filter((clip) => clip.kind === kind)
      .sort((a, b) => a.start - b.start);
    for (const clip of sorted) {
      let lane = 0;
      while (
        lane < lanes[kind].length &&
        lanes[kind][lane] > clip.start + 0.001
      ) {
        lane += 1;
      }
      lanes[kind][lane] = clipEnd(clip);
      laneOf.set(clip.id, lane);
    }
  }
  return { lanes, laneOf };
}

export function Timeline() {
  const {
    clips,
    duration,
    time,
    zoom,
    selectedId,
    snapping,
    mediaRef,
    select,
    seek,
    setZoom,
    toggleSnapping,
    moveClip,
    trimClip,
    removeClip,
    duplicateClip,
    splitAtPlayhead,
    undo,
    redo,
    canUndo,
    canRedo,
    importMediaFiles,
    addAssetToTimeline,
  } = useStudio();

  const scrollRef = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<DragState | null>(null);
  const dragRef = useRef<DragState | null>(null);
  dragRef.current = drag;
  const [dropping, setDropping] = useState(false);

  /**
   * Puts a dropped file on the timeline where it was dropped.
   *
   * The file is brought into the project first, so it is kept on the device
   * like any other, and then put on the timeline at the point the pointer
   * let go.
   */
  const dropFiles = useCallback(
    async (event: React.DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      setDropping(false);
      const files = Array.from(event.dataTransfer?.files ?? []);
      if (files.length === 0) return;

      const box = scrollRef.current?.getBoundingClientRect();
      const x = event.clientX - (box?.left ?? 0) + (scrollRef.current?.scrollLeft ?? 0);
      const at = Math.max(0, x / zoom);

      const result = await importMediaFiles(files);
      if (result.problems.length > 0) {
        toast.error(result.problems.slice(0, 3).join(" "));
      }
      result.assets.forEach((asset, index) => {
        addAssetToTimeline(asset, at + index * 0.5);
      });
    },
    [addAssetToTimeline, importMediaFiles, zoom],
  );

  const total = Math.max(duration + 4, 12);
  const width = total * zoom;
  const { lanes, laneOf } = useMemo(() => lanesFor(clips), [clips]);

  const laneCount = (kind: ClipKind) => Math.max(1, lanes[kind].length);

  /* ---------------------------------------------------------------- */
  /* Dragging                                                          */
  /* ---------------------------------------------------------------- */

  const snap = useCallback(
    (value: number, ignoreId: string) => {
      if (!snapping) return value;
      const targets = [0, duration];
      for (const clip of clips) {
        if (clip.id === ignoreId) continue;
        targets.push(clip.start, clipEnd(clip));
      }
      let best = value;
      let bestDistance = 0.12;
      for (const target of targets) {
        const distance = Math.abs(target - value);
        if (distance < bestDistance) {
          bestDistance = distance;
          best = target;
        }
      }
      return best;
    },
    [clips, duration, snapping],
  );

  const startDrag = useCallback(
    (
      event: React.PointerEvent,
      clip: Clip,
      mode: DragMode,
    ) => {
      event.stopPropagation();
      select(clip.id);
      const next: DragState = {
        id: clip.id,
        mode,
        originX: event.clientX,
        originStart: clip.start,
        originDuration: clip.duration,
        delta: 0,
      };
      dragRef.current = next;
      setDrag(next);
      (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
    },
    [select],
  );

  const onPointerMove = useCallback(
    (event: React.PointerEvent) => {
      const current = dragRef.current;
      if (!current) return;
      const delta = (event.clientX - current.originX) / zoom;
      setDrag({ ...current, delta });
    },
    [zoom],
  );

  const endDrag = useCallback(
    (event: React.PointerEvent) => {
      const current = dragRef.current;
      if (!current) return;
      const element = event.currentTarget as HTMLElement;
      if (element.hasPointerCapture?.(event.pointerId)) {
        element.releasePointerCapture(event.pointerId);
      }
      const delta = (event.clientX - current.originX) / zoom;
      const clip = clips.find((item) => item.id === current.id);
      dragRef.current = null;
      setDrag(null);
      if (!clip || Math.abs(delta) < 0.01) return;

      if (current.mode === "move") {
        const start = snap(current.originStart + delta, current.id);
        moveClip(current.id, Math.max(0, start));
        return;
      }
      if (current.mode === "trim-start") {
        const start = snap(current.originStart + delta, current.id);
        trimClip(current.id, "start", Math.max(0, start));
        return;
      }
      const end = snap(current.originStart + current.originDuration + delta, current.id);
      trimClip(current.id, "end", end);
    },
    [clips, moveClip, snap, trimClip],
  );

  /* ---------------------------------------------------------------- */
  /* Playhead                                                          */
  /* ---------------------------------------------------------------- */

  const seekFromPointer = useCallback(
    (event: React.PointerEvent<HTMLDivElement>) => {
      const box = event.currentTarget.getBoundingClientRect();
      const seconds = (event.clientX - box.left) / zoom;
      seek(Math.max(0, Math.min(seconds, total)));
    },
    [seek, total, zoom],
  );

  useEffect(() => {
    const handle = (event: KeyboardEvent) => {
      if (!(event.target instanceof HTMLElement)) return;
      const tag = event.target.tagName.toLowerCase();
      if (tag === "input" || tag === "textarea" || event.metaKey || event.ctrlKey) {
        return;
      }
      if (event.key === " ") {
        event.preventDefault();
      }
    };
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, []);

  const ticks = useMemo(() => {
    const step = zoom > 120 ? 0.5 : zoom > 60 ? 1 : 2;
    const result: number[] = [];
    for (let value = 0; value <= total; value += step) result.push(value);
    return result;
  }, [total, zoom]);

  const positionOf = useCallback(
    (clip: Clip) => {
      const current = drag && drag.id === clip.id ? drag : null;
      let start = clip.start;
      let length = clip.duration;
      if (current) {
        if (current.mode === "move") {
          start = Math.max(0, current.originStart + current.delta);
        } else if (current.mode === "trim-start") {
          start = Math.max(0, current.originStart + current.delta);
          length = current.originDuration - (start - current.originStart);
        } else {
          length = Math.max(0.2, current.originDuration + current.delta);
        }
      }
      return { start, length };
    },
    [drag],
  );

  return (
    <section className="flex h-[268px] shrink-0 flex-col border-t border-white/10 bg-[#14182a]">
      {/* Toolbar */}
      <div className="flex items-center gap-1 border-b border-white/10 px-3 py-1.5 text-white">
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="ghost"
              size="icon"
              disabled={!canUndo}
              onClick={undo}
              className="size-7 text-white/70 hover:bg-white/10 hover:text-white disabled:opacity-30"
              aria-label="Undo"
            >
              <Undo2 className="size-3.5" />
            </Button>
          </TooltipTrigger>
          <TooltipContent>Undo</TooltipContent>
        </Tooltip>
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="ghost"
              size="icon"
              disabled={!canRedo}
              onClick={redo}
              className="size-7 text-white/70 hover:bg-white/10 hover:text-white disabled:opacity-30"
              aria-label="Redo"
            >
              <Redo2 className="size-3.5" />
            </Button>
          </TooltipTrigger>
          <TooltipContent>Redo</TooltipContent>
        </Tooltip>

        <span className="mx-1 h-4 w-px bg-white/10" />

        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="ghost"
              size="icon"
              onClick={splitAtPlayhead}
              className="size-7 text-white/70 hover:bg-white/10 hover:text-white"
              aria-label="Split at the playhead"
            >
              <Scissors className="size-3.5" />
            </Button>
          </TooltipTrigger>
          <TooltipContent>Split at playhead (S)</TooltipContent>
        </Tooltip>
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="ghost"
              size="icon"
              disabled={!selectedId}
              onClick={() => selectedId && duplicateClip(selectedId)}
              className="size-7 text-white/70 hover:bg-white/10 hover:text-white disabled:opacity-30"
              aria-label="Duplicate the selected clip"
            >
              <Copy className="size-3.5" />
            </Button>
          </TooltipTrigger>
          <TooltipContent>Duplicate</TooltipContent>
        </Tooltip>
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="ghost"
              size="icon"
              disabled={!selectedId}
              onClick={() => selectedId && removeClip(selectedId)}
              className="size-7 text-white/70 hover:bg-white/10 hover:text-white disabled:opacity-30"
              aria-label="Delete the selected clip"
            >
              <Trash2 className="size-3.5" />
            </Button>
          </TooltipTrigger>
          <TooltipContent>Delete</TooltipContent>
        </Tooltip>
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="ghost"
              size="icon"
              onClick={toggleSnapping}
              className={cn(
                "size-7 hover:bg-white/10",
                snapping ? "text-[#3764db]" : "text-white/50",
              )}
              aria-label="Snap to the nearest cut"
            >
              <Magnet className="size-3.5" />
            </Button>
          </TooltipTrigger>
          <TooltipContent>Snapping</TooltipContent>
        </Tooltip>

        <span
          data-testid="project-duration"
          data-seconds={duration.toFixed(3)}
          className="ml-2 font-mono text-[11px] tabular-nums text-white/50"
        >
          {formatTime(duration)}
        </span>

        <div className="ml-auto flex items-center gap-2">
          <Minus className="size-3 text-white/40" />
          <Slider
            value={[zoom]}
            min={24}
            max={220}
            step={4}
            onValueChange={([value]) => setZoom(value)}
            className="w-28"
            aria-label="Timeline zoom"
          />
          <Plus className="size-3 text-white/40" />
        </div>
      </div>

      {/* Tracks */}
      <div className="flex min-h-0 flex-1">
        <div className="w-[132px] shrink-0 border-r border-white/10 bg-[#121218]">
          <div className="h-7 border-b border-white/10" />
          {TRACKS.map((track) => (
            <div
              key={track.kind}
              className="flex items-center gap-2 border-b border-white/5 px-3 text-[11px] font-medium text-white/60"
              style={{ height: laneCount(track.kind) * LANE_HEIGHT }}
            >
              <track.icon className="size-3.5" />
              {track.label}
              <span className="ml-auto text-white/30">
                {clips.filter((clip) => clip.kind === track.kind).length}
              </span>
            </div>
          ))}
        </div>

        <div
          ref={scrollRef}
          className={cn(
            "relative min-w-0 flex-1 overflow-x-auto overflow-y-auto",
            dropping && "outline outline-2 -outline-offset-2 outline-[#3764db]",
          )}
          data-testid="timeline-dropzone"
          onDragOver={(event) => {
            if (!event.dataTransfer?.types?.includes("Files")) return;
            event.preventDefault();
            setDropping(true);
          }}
          onDragLeave={() => setDropping(false)}
          onDrop={(event) => void dropFiles(event)}
        >
          <div className="relative" style={{ width }}>
            {/* Ruler */}
            <div
              className="sticky top-0 z-20 h-7 cursor-pointer border-b border-white/10 bg-[#14182a]"
              onPointerDown={seekFromPointer}
            >
              {ticks.map((tick) => (
                <div
                  key={tick}
                  className="absolute top-0 h-full border-l border-white/10 pl-1 text-[10px] leading-7 text-white/35"
                  style={{ left: tick * zoom }}
                >
                  {formatTime(tick).slice(0, -3)}
                </div>
              ))}
            </div>

            {/* Tracks */}
            {TRACKS.map((track) => (
              <div
                key={track.kind}
                className="relative border-b border-white/5"
                style={{ height: laneCount(track.kind) * LANE_HEIGHT }}
                onPointerDown={seekFromPointer}
              >
                {clips
                  .filter((clip) => clip.kind === track.kind)
                  .map((clip) => {
                    const { start, length } = positionOf(clip);
                    const selected = clip.id === selectedId;
                    return (
                      <div
                        key={clip.id}
                        role="button"
                        tabIndex={0}
                        data-testid="timeline-clip"
                        data-clip-id={clip.id}
                        data-clip-kind={clip.kind}
                        onPointerDown={(event) => startDrag(event, clip, "move")}
                        onPointerMove={onPointerMove}
                        onPointerUp={endDrag}
                        onPointerCancel={endDrag}
                        className={cn(
                          "group absolute flex cursor-grab items-center gap-1.5 overflow-hidden rounded-md border px-2 text-[11px] font-medium shadow-sm transition",
                          selected
                            ? "border-[#3764db] ring-1 ring-[#3764db]/60"
                            : "border-white/15 hover:border-white/35",
                          clip.kind === "text"
                            ? "bg-[#8c45cf]/70 text-white"
                            : clip.kind === "audio"
                              ? "bg-[#3764db]/70 text-white"
                              : "bg-[#008fba]/70 text-white",
                        )}
                        style={{
                          left: start * zoom,
                          width: Math.max(18, length * zoom),
                          top: (laneOf.get(clip.id) ?? 0) * LANE_HEIGHT + 6,
                          height: LANE_HEIGHT - 12,
                        }}
                      >
                        <span
                          className="absolute inset-y-0 left-0 w-1.5 cursor-ew-resize bg-white/0 group-hover:bg-white/30"
                          onPointerDown={(event) => startDrag(event, clip, "trim-start")}
                        />
                        <span className="truncate">{clip.name}</span>
                        <span
                          className="absolute inset-y-0 right-0 w-1.5 cursor-ew-resize bg-white/0 group-hover:bg-white/30"
                          onPointerDown={(event) => startDrag(event, clip, "trim-end")}
                        />
                      </div>
                    );
                  })}
              </div>
            ))}

            {/* Playhead */}
            <div
              className="pointer-events-none absolute top-0 z-30 h-full w-px bg-[#f43f5e]"
              style={{ left: time * zoom }}
            >
              <div className="absolute -left-[5px] -top-[3px] h-2.5 w-2.5 rotate-45 rounded-[2px] bg-[#f43f5e]" />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
