"use client";

import { useCallback } from "react";
import { RotateCcw, Trash2 } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import {
  ANIMATIONS,
  ASPECTS,
  type AspectKey,
  type Clip,
  defaultCrop,
  fillCrop,
} from "@/lib/editor";
import { cn } from "@/lib/utils";

import { useStudio } from "./studio-context";

function Row({
  label,
  value,
  children,
}: {
  label: string;
  value?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-white/55">{label}</span>
        {value ? (
          <span className="font-mono tabular-nums text-white/80">{value}</span>
        ) : null}
      </div>
      {children}
    </div>
  );
}

function SliderField({
  label,
  value,
  min,
  max,
  step = 0.01,
  display,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  display?: string;
  onChange: (value: number) => void;
}) {
  return (
    <Row label={label} value={display}>
      <Slider
        min={min}
        max={max}
        step={step}
        value={[value]}
        onValueChange={([next]) => onChange(next)}
        className="[&_[data-slot=slider-track]]:bg-white/10 [&_[data-slot=slider-range]]:bg-[#3764db]"
      />
    </Row>
  );
}

const inputClass =
  "w-full rounded-lg border border-white/10 bg-black/40 px-2.5 py-1.5 text-[11px] text-white placeholder:text-white/25 outline-none transition focus:border-[#3764db]/70";

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="space-y-3 border-t border-white/10 pt-4 first:border-t-0 first:pt-0">
      <h3 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-white/40">
        {title}
      </h3>
      {children}
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Clip inspector                                                      */
/* ------------------------------------------------------------------ */

function ClipInspector({ clip }: { clip: Clip }) {
  const { updateClip, removeClip, project, assetsMap } = useStudio();
  const asset = clip.assetId ? assetsMap.get(clip.assetId) : undefined;

  const set = useCallback(
    (patch: Partial<Clip>) => updateClip(clip.id, patch),
    [clip.id, updateClip],
  );

  const fill = () => {
    if (!asset || !asset.width || !asset.height) {
      toast.error("This clip has no source size to work from.");
      return;
    }
    set({
      crop: fillCrop(asset.width, asset.height, project.width, project.height),
      fit: "cover",
    });
  };

  return (
    <div className="space-y-4">
      <div className="space-y-1.5">
        <input
          value={clip.name}
          onChange={(event) => set({ name: event.target.value })}
          className={cn(inputClass, "h-8 text-xs font-medium")}
          aria-label="Clip name"
        />
        <p className="text-[10px] capitalize text-white/35">
          {clip.kind} · {clip.duration.toFixed(2)}s
        </p>
      </div>

      {clip.kind === "text" && (
        <Section title="Text">
          <textarea
            value={clip.text}
            onChange={(event) => set({ text: event.target.value })}
            rows={3}
            className={cn(inputClass, "resize-y leading-relaxed")}
            aria-label="Caption text"
          />
          <SliderField
            label="Size"
            value={clip.fontSize}
            min={0.015}
            max={0.2}
            step={0.001}
            display={`${(clip.fontSize * 100).toFixed(1)}%`}
            onChange={(value) => set({ fontSize: value })}
          />
          <div className="flex items-center gap-2">
            <input
              type="color"
              value={clip.color}
              onChange={(event) => set({ color: event.target.value })}
              className="h-8 w-10 cursor-pointer rounded-lg border border-white/10 bg-transparent"
              aria-label="Text colour"
            />
            <button
              type="button"
              onClick={() => set({ bold: !clip.bold })}
              className={cn(
                "h-8 flex-1 rounded-lg border text-[11px] transition",
                clip.bold
                  ? "border-[#3764db]/70 bg-[#3764db]/10 text-white"
                  : "border-white/10 bg-white/[0.03] text-white/60",
              )}
            >
              Bold
            </button>
          </div>
        </Section>
      )}

      <Section title="Transform">
        <SliderField
          label="Scale"
          value={clip.scale}
          min={0.1}
          max={4}
          display={`${Math.round(clip.scale * 100)}%`}
          onChange={(value) => set({ scale: value })}
        />
        <SliderField
          label="Position X"
          value={clip.x}
          min={-1}
          max={1}
          display={`${(clip.x * 100).toFixed(0)}%`}
          onChange={(value) => set({ x: value })}
        />
        <SliderField
          label="Position Y"
          value={clip.y}
          min={-1}
          max={1}
          display={`${(clip.y * 100).toFixed(0)}%`}
          onChange={(value) => set({ y: value })}
        />
        <SliderField
          label="Rotation"
          value={clip.rotation}
          min={-180}
          max={180}
          step={1}
          display={`${Math.round(clip.rotation)}°`}
          onChange={(value) => set({ rotation: value })}
        />
        <SliderField
          label="Opacity"
          value={clip.opacity}
          min={0}
          max={1}
          display={`${Math.round(clip.opacity * 100)}%`}
          onChange={(value) => set({ opacity: value })}
        />
        {clip.kind !== "text" && (
          <div className="flex gap-1.5">
            {(["cover", "contain"] as const).map((fit) => (
              <button
                key={fit}
                type="button"
                onClick={() => set({ fit })}
                className={cn(
                  "flex-1 rounded-lg border px-2 py-1.5 text-[11px] capitalize transition",
                  clip.fit === fit
                    ? "border-[#3764db]/70 bg-[#3764db]/10 text-white"
                    : "border-white/10 bg-white/[0.03] text-white/60",
                )}
              >
                {fit}
              </button>
            ))}
          </div>
        )}
      </Section>

      {clip.kind !== "text" && (
        <Section title="Crop">
          <div className="grid grid-cols-2 gap-2">
            {(["top", "right", "bottom", "left"] as const).map((edge) => (
              <Row
                key={edge}
                label={edge}
                value={`${Math.round(clip.crop[edge] * 100)}%`}
              >
                <Slider
                  min={0}
                  max={0.45}
                  step={0.005}
                  value={[clip.crop[edge]]}
                  onValueChange={([value]) =>
                    set({ crop: { ...clip.crop, [edge]: value } })
                  }
                  className="[&_[data-slot=slider-track]]:bg-white/10 [&_[data-slot=slider-range]]:bg-[#3764db]"
                />
              </Row>
            ))}
          </div>
          <div className="flex gap-1.5">
            <Button
              variant="outline"
              onClick={fill}
              className="h-8 flex-1 border-white/15 bg-white/[0.03] text-[11px] text-white/80 hover:bg-white/10 hover:text-white"
            >
              Fill frame
            </Button>
            <Button
              variant="outline"
              onClick={() => set({ crop: defaultCrop() })}
              className="h-8 flex-1 border-white/15 bg-white/[0.03] text-[11px] text-white/80 hover:bg-white/10 hover:text-white"
            >
              <RotateCcw className="size-3.5" />
              Reset
            </Button>
          </div>
        </Section>
      )}

      <Section title="Motion">
        <div className="grid grid-cols-2 gap-1.5">
          {ANIMATIONS.map((animation) => (
            <button
              key={animation.value}
              type="button"
              onClick={() => set({ animation: animation.value })}
              className={cn(
                "rounded-lg border px-2 py-1.5 text-left text-[11px] transition",
                clip.animation === animation.value
                  ? "border-[#3764db]/70 bg-[#3764db]/10 text-white"
                  : "border-white/10 bg-white/[0.03] text-white/60",
              )}
            >
              {animation.label}
            </button>
          ))}
        </div>
      </Section>

      <Section title="Timing">
        <div className="grid grid-cols-2 gap-2">
          <label className="space-y-1">
            <span className="block text-[11px] text-white/55">Start (s)</span>
            <input
              value={clip.start.toFixed(2)}
              onChange={(event) =>
                set({ start: Math.max(0, Number(event.target.value) || 0) })
              }
              className={inputClass}
              inputMode="decimal"
            />
          </label>
          <label className="space-y-1">
            <span className="block text-[11px] text-white/55">Length (s)</span>
            <input
              value={clip.duration.toFixed(2)}
              onChange={(event) =>
                set({ duration: Math.max(0.2, Number(event.target.value) || 0.2) })
              }
              className={inputClass}
              inputMode="decimal"
            />
          </label>
        </div>
        {clip.kind !== "text" && (
          <>
            <SliderField
              label="Speed"
              value={clip.speed}
              min={0.25}
              max={4}
              step={0.05}
              display={`${clip.speed.toFixed(2)}x`}
              onChange={(value) => set({ speed: value })}
            />
            <SliderField
              label="Volume"
              value={clip.volume}
              min={0}
              max={1}
              display={`${Math.round(clip.volume * 100)}%`}
              onChange={(value) => set({ volume: value })}
            />
          </>
        )}
      </Section>

      <Button
        variant="outline"
        onClick={() => removeClip(clip.id)}
        className="h-9 w-full border-rose-500/30 bg-rose-500/10 text-[11px] text-rose-200 hover:bg-rose-500/20 hover:text-rose-100"
      >
        <Trash2 className="size-3.5" />
        Delete clip
      </Button>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Project inspector                                                   */
/* ------------------------------------------------------------------ */

function ProjectInspector() {
  const { project, clips, duration, setAspect } = useStudio();
  const aspect =
    (Object.keys(ASPECTS) as AspectKey[]).find(
      (key) => ASPECTS[key].width === project.width,
    ) ?? "16:9";

  return (
    <div className="space-y-4">
      <p className="text-[11px] leading-relaxed text-white/45">
        Nothing is selected. Pick a clip on the timeline to change how it looks,
        or drop a new one from the media panel.
      </p>

      <Section title="Project">
        <div className="space-y-1.5">
          <span className="block text-[11px] text-white/55">Name</span>
          <input value={project.name} readOnly className={inputClass} />
        </div>
        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2">
            <p className="text-[10px] text-white/40">Resolution</p>
            <p className="font-mono text-xs text-white/85">
              {project.width}×{project.height}
            </p>
          </div>
          <div className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2">
            <p className="text-[10px] text-white/40">Length</p>
            <p className="font-mono text-xs text-white/85">
              {duration.toFixed(2)}s
            </p>
          </div>
        </div>
      </Section>

      <Section title="Aspect ratio">
        <div className="grid grid-cols-2 gap-1.5">
          {(Object.keys(ASPECTS) as AspectKey[]).map((key) => (
            <button
              key={key}
              type="button"
              onClick={() => setAspect(key)}
              className={cn(
                "rounded-lg border px-2 py-1.5 text-left transition",
                aspect === key
                  ? "border-[#3764db]/70 bg-[#3764db]/10 text-white"
                  : "border-white/10 bg-white/[0.03] text-white/60",
              )}
            >
              <span className="block text-[11px] font-medium">{key}</span>
              <span className="block text-[10px] opacity-60">
                {ASPECTS[key].width}×{ASPECTS[key].height}
              </span>
            </button>
          ))}
        </div>
      </Section>

      <Section title="Timeline">
        <div className="grid grid-cols-3 gap-2">
          {(["video", "text", "audio"] as const).map((kind) => (
            <div
              key={kind}
              className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2"
            >
              <p className="text-[10px] capitalize text-white/40">{kind}</p>
              <p className="font-mono text-sm text-white/85">
                {clips.filter((clip) => clip.kind === kind).length}
              </p>
            </div>
          ))}
        </div>
      </Section>
    </div>
  );
}

/* ------------------------------------------------------------------ */

export function Inspector() {
  const { selected } = useStudio();

  return (
    <aside className="flex w-[290px] shrink-0 flex-col border-l border-white/10 bg-[#14182a]">
      <div className="border-b border-white/10 px-4 py-3">
        <h2 className="text-sm font-semibold text-white">Properties</h2>
        <p className="text-[11px] text-white/40">
          {selected ? "Selected clip" : "Project settings"}
        </p>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto p-4">
        {selected ? <ClipInspector clip={selected} /> : <ProjectInspector />}
      </div>
    </aside>
  );
}
