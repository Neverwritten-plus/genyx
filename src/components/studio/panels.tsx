"use client";

import { useCallback, useMemo, useRef, useState } from "react";
import {
  AudioLines,
  Bot,
  Check,
  Film,
  Image as ImageIcon,
  Loader2,
  Music4,
  Palette,
  Plus,
  Sparkles,
  Trash2,
  Type,
  Upload,
  Wand2,
} from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import {
  ANIMATIONS,
  type ClipFilter,
  type MediaAsset,
  defaultFilter,
  fillCrop,
  makeAssetClip,
  makeTextClip,
} from "@/lib/editor";
import { MOODS, type Mood } from "@/lib/audio";
import { cn } from "@/lib/utils";

import { AiPanel } from "./ai-panel";
import { assetFromFile } from "./files";
import { renderMusic } from "./music";
import { useStudio } from "./studio-context";

/* ------------------------------------------------------------------ */
/* Shared building blocks                                              */
/* ------------------------------------------------------------------ */

function PanelSection({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="space-y-2.5 border-t border-white/10 pt-4 first:border-t-0 first:pt-0">
      <h3 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-white/40">
        {title}
      </h3>
      {children}
    </section>
  );
}

function LabeledSlider({
  label,
  value,
  min,
  max,
  step = 0.01,
  format,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  format?: (value: number) => string;
  onChange: (value: number) => void;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-white/60">{label}</span>
        <span className="font-mono tabular-nums text-white/85">
          {format ? format(value) : value.toFixed(2)}
        </span>
      </div>
      <Slider
        min={min}
        max={max}
        step={step}
        value={[value]}
        onValueChange={([next]) => onChange(next)}
        className="[&_[data-slot=slider-track]]:bg-white/10 [&_[data-slot=slider-range]]:bg-[#3764db]"
      />
    </div>
  );
}

function EmptyHint({ text }: { text: string }) {
  return (
    <p className="rounded-xl border border-dashed border-white/15 bg-white/[0.03] px-3 py-6 text-center text-[11px] leading-relaxed text-white/45">
      {text}
    </p>
  );
}

/* ------------------------------------------------------------------ */
/* Media                                                               */
/* ------------------------------------------------------------------ */

function AssetThumb({ asset }: { asset: MediaAsset }) {
  if (asset.kind === "image") {
    // eslint-disable-next-line @next/next/no-img-element
    return (
      <img
        src={asset.url}
        alt={asset.name}
        className="size-full object-cover"
        draggable={false}
      />
    );
  }
  if (asset.kind === "video") {
    return (
      <video
        src={asset.url}
        muted
        playsInline
        preload="metadata"
        className="size-full object-cover"
      />
    );
  }
  return (
    <div className="flex size-full items-center justify-center bg-gradient-to-br from-emerald-500/40 to-teal-500/20">
      <AudioLines className="size-5 text-white/80" />
    </div>
  );
}

function MediaPanel() {
  const { assets, addAssetToTimeline, removeAsset, importMediaFiles } = useStudio();
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);

  const importFiles = useCallback(
    async (files: FileList | File[]) => {
      setBusy(true);
      let result = { imported: 0, problems: [] as string[] };
      try {
        result = await importMediaFiles(Array.from(files));
      } finally {
        setBusy(false);
      }
      if (result.problems.length > 0) {
        toast.error(result.problems.slice(0, 3).join(" "));
      }
      if (result.imported > 0) {
        toast.success(
          `${result.imported} file${result.imported > 1 ? "s" : ""} imported`,
        );
      } else if (result.problems.length === 0) {
        toast.error("Use a video, image or audio file.");
      }
    },
    [importMediaFiles],
  );

  return (
    <div className="space-y-4">
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          if (event.dataTransfer.files.length) {
            void importFiles(event.dataTransfer.files);
          }
        }}
        className={cn(
          "flex w-full flex-col items-center gap-1.5 rounded-2xl border border-dashed px-4 py-6 text-center transition",
          dragging
            ? "border-[#3764db]/70 bg-[#3764db]/10"
            : "border-white/15 bg-white/[0.03] hover:border-white/30",
        )}
      >
        {busy ? (
          <Loader2 className="size-5 animate-spin text-[#3764db]" />
        ) : (
          <Upload className="size-5 text-white/60" />
        )}
        <span className="text-xs font-medium text-white/85">
          Import media
        </span>
        <span className="text-[11px] text-white/40">
          Drop video, image or audio here
        </span>
      </button>
      <input
        ref={inputRef}
        type="file"
        multiple
        accept="video/*,image/*,audio/*"
        className="hidden"
        onChange={(event) => {
          if (event.target.files?.length) void importFiles(event.target.files);
          event.target.value = "";
        }}
      />

      {assets.length === 0 ? (
        <EmptyHint text="Nothing here yet. Import a clip to start editing." />
      ) : (
        <div className="grid grid-cols-2 gap-2">
          {assets.map((asset) => (
            <div
              key={asset.id}
              className="group relative overflow-hidden rounded-xl border border-white/10 bg-black/40"
            >
              <div className="aspect-video w-full overflow-hidden">
                <AssetThumb asset={asset} />
              </div>
              <div className="flex items-center gap-1 px-2 py-1.5">
                <span
                  data-testid="media-asset-name"
                  className="truncate text-[10px] text-white/70"
                >
                  {asset.name}
                </span>
                <button
                  type="button"
                  onClick={() => void removeAsset(asset.id)}
                  className="grid size-6 shrink-0 place-items-center rounded-md bg-white/10 text-white/60 transition hover:bg-red-500/70 hover:text-white"
                  aria-label={`Remove ${asset.name} from this project`}
                  title="Remove from this project"
                >
                  <Trash2 className="size-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => addAssetToTimeline(asset)}
                  className="ml-auto grid size-6 shrink-0 place-items-center rounded-md bg-white/10 text-white/80 transition hover:bg-[#3764db] hover:text-white"
                  aria-label={`Add ${asset.name} to the timeline`}
                >
                  <Plus className="size-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Audio                                                               */
/* ------------------------------------------------------------------ */

function AudioPanel() {
  const { assets, addAsset, addAssetToTimeline, addClip, duration, time } =
    useStudio();
  const inputRef = useRef<HTMLInputElement>(null);
  const [mood, setMood] = useState<Mood>("ambient");
  const [busy, setBusy] = useState(false);

  const audioAssets = useMemo(
    () => assets.filter((asset) => asset.kind === "audio"),
    [assets],
  );

  const importAudio = useCallback(
    async (files: FileList | File[]) => {
      for (const file of Array.from(files)) {
        const asset = await assetFromFile(file);
        if (asset && asset.kind === "audio") addAsset(asset);
      }
    },
    [addAsset],
  );

  const generate = useCallback(async () => {
    setBusy(true);
    try {
      const seconds = Math.max(6, Math.min(180, Math.round(duration || 12)));
      const rendered = await renderMusic(mood, seconds);
      if (!rendered) {
        toast.error("This browser cannot render music. Use Chrome or Edge.");
        return;
      }
      const file = new File([rendered.blob], `genyx-${mood}.webm`, {
        type: "audio/webm",
      });
      const asset = await assetFromFile(file);
      if (!asset) {
        toast.error("Could not build the music track.");
        return;
      }
      addAsset(asset);
      const clip = makeAssetClip(asset, time);
      clip.inPoint = Math.min(rendered.lead, Math.max(0, asset.duration - 0.5));
      clip.duration = Math.max(
        0.5,
        Math.min(seconds, asset.duration - clip.inPoint),
      );
      addClip(clip);
      toast.success("Music added to the timeline");
    } catch {
      toast.error("Could not generate music.");
    } finally {
      setBusy(false);
    }
  }, [addAsset, addClip, duration, mood, time]);

  return (
    <div className="space-y-4">
      <PanelSection title="AI music">
        <div className="grid grid-cols-2 gap-2">
          {MOODS.map((option) => (
            <button
              key={option.value}
              type="button"
              onClick={() => setMood(option.value)}
              className={cn(
                "rounded-xl border px-3 py-2 text-left transition",
                mood === option.value
                  ? "border-[#3764db]/70 bg-[#3764db]/10"
                  : "border-white/10 bg-white/[0.03] hover:border-white/25",
              )}
            >
              <span className="flex items-center gap-1.5 text-[11px] font-medium text-white/90">
                {mood === option.value && (
                  <Check className="size-3 text-[#3764db]" aria-hidden />
                )}
                {option.label}
              </span>
              <span className="mt-0.5 block text-[10px] text-white/40">
                {option.hint}
              </span>
            </button>
          ))}
        </div>
        <Button
          onClick={() => void generate()}
          disabled={busy}
          className="h-9 w-full bg-[#3764db] text-white hover:bg-[#2e6be5]"
        >
          {busy ? (
            <Loader2 className="size-4 animate-spin" />
          ) : (
            <Music4 className="size-4" />
          )}
          {busy ? "Rendering…" : `Add ${MOODS.find((m) => m.value === mood)?.label}`}
        </Button>
      </PanelSection>

      <PanelSection title="Your audio">
        <Button
          variant="outline"
          onClick={() => inputRef.current?.click()}
          className="h-9 w-full border-white/15 bg-white/[0.03] text-white/80 hover:bg-white/10 hover:text-white"
        >
          <Upload className="size-4" />
          Import a track
        </Button>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept="audio/*"
          className="hidden"
          onChange={(event) => {
            if (event.target.files?.length) void importAudio(event.target.files);
            event.target.value = "";
          }}
        />
        {audioAssets.length === 0 ? (
          <EmptyHint text="Import a voice track, or generate music above." />
        ) : (
          <div className="space-y-1.5">
            {audioAssets.map((asset) => (
              <button
                key={asset.id}
                type="button"
                onClick={() => addAssetToTimeline(asset)}
                className="flex w-full items-center gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2 text-left transition hover:border-white/25"
              >
                <AudioLines className="size-4 shrink-0 text-emerald-300" />
                <span className="min-w-0 flex-1 truncate text-[11px] text-white/80">
                  {asset.name}
                </span>
                <Plus className="size-3.5 shrink-0 text-white/45" />
              </button>
            ))}
          </div>
        )}
      </PanelSection>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Text                                                                */
/* ------------------------------------------------------------------ */

const TEXT_PRESETS = [
  {
    key: "title",
    label: "Title",
    hint: "Big centred headline",
    text: "Your title",
    fontSize: 0.09,
    y: 0,
    bold: true,
  },
  {
    key: "heading",
    label: "Heading",
    hint: "Top of the frame",
    text: "Big idea goes here",
    fontSize: 0.12,
    y: -0.3,
    bold: true,
  },
  {
    key: "subtitle",
    label: "Subtitle",
    hint: "Under the subject",
    text: "A subtitle line",
    fontSize: 0.055,
    y: 0.3,
    bold: true,
  },
  {
    key: "caption",
    label: "Caption",
    hint: "Reading captions",
    text: "Caption",
    fontSize: 0.042,
    y: 0.38,
    bold: false,
  },
  {
    key: "lower",
    label: "Lower third",
    hint: "Name and role",
    text: "Name · Role",
    fontSize: 0.038,
    y: 0.3,
    bold: true,
  },
] as const;

function TextPanel() {
  const { addClip, time, project } = useStudio();

  const addPreset = useCallback(
    (preset: (typeof TEXT_PRESETS)[number]) => {
      const clip = makeTextClip(time, preset.text);
      clip.name = preset.label;
      clip.fontSize = preset.fontSize;
      clip.y = preset.y;
      clip.bold = preset.bold;
      addClip(clip);
      toast.success(`${preset.label} added`);
    },
    [addClip, time],
  );

  return (
    <div className="space-y-4">
      <p className="text-[11px] leading-relaxed text-white/45">
        Text is placed at the playhead ({project.width}×{project.height}) and
        lands on its own track.
      </p>
      <div className="grid grid-cols-2 gap-2">
        {TEXT_PRESETS.map((preset) => (
          <button
            key={preset.key}
            type="button"
            onClick={() => addPreset(preset)}
            className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2.5 text-left transition hover:border-white/25"
          >
            <span
              className="block truncate text-[11px] font-medium text-white/90"
              style={{ fontSize: Math.max(11, preset.fontSize * 90) }}
            >
              {preset.label}
            </span>
            <span className="mt-0.5 block text-[10px] text-white/40">
              {preset.hint}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Effects                                                             */
/* ------------------------------------------------------------------ */

function EffectsPanel() {
  const { selected, updateClip, project, assetsMap } = useStudio();

  if (!selected) {
    return (
      <EmptyHint text="Select a clip on the timeline to adjust how it looks and moves." />
    );
  }

  const asset = selected.assetId ? assetsMap.get(selected.assetId) : undefined;

  const setFilter = (patch: Partial<ClipFilter>) =>
    updateClip(selected.id, { filter: { ...selected.filter, ...patch } });

  const reframe = () => {
    if (!asset || !asset.width || !asset.height) {
      toast.error("This clip has no source dimensions to reframe.");
      return;
    }
    updateClip(selected.id, {
      crop: fillCrop(
        asset.width,
        asset.height,
        project.width,
        project.height,
      ),
      fit: "cover",
    });
    toast.success("Reframed to fill the frame");
  };

  return (
    <div className="space-y-4">
      <PanelSection title="Animation">
        <div className="grid grid-cols-2 gap-2">
          {ANIMATIONS.map((animation) => (
            <button
              key={animation.value}
              type="button"
              onClick={() =>
                updateClip(selected.id, { animation: animation.value })
              }
              className={cn(
                "rounded-xl border px-3 py-2 text-left transition",
                selected.animation === animation.value
                  ? "border-[#3764db]/70 bg-[#3764db]/10"
                  : "border-white/10 bg-white/[0.03] hover:border-white/25",
              )}
            >
              <span className="block text-[11px] font-medium text-white/90">
                {animation.label}
              </span>
              <span className="mt-0.5 block text-[10px] text-white/40">
                {animation.hint}
              </span>
            </button>
          ))}
        </div>
      </PanelSection>

      <PanelSection title="Adjust">
        <LabeledSlider
          label="Brightness"
          value={selected.filter.brightness}
          min={0.4}
          max={1.8}
          onChange={(value) => setFilter({ brightness: value })}
        />
        <LabeledSlider
          label="Contrast"
          value={selected.filter.contrast}
          min={0.4}
          max={2}
          onChange={(value) => setFilter({ contrast: value })}
        />
        <LabeledSlider
          label="Saturation"
          value={selected.filter.saturation}
          min={0}
          max={2.5}
          onChange={(value) => setFilter({ saturation: value })}
        />
        <LabeledSlider
          label="Blur"
          value={selected.filter.blur}
          min={0}
          max={20}
          step={0.5}
          format={(value) => `${value.toFixed(0)}px`}
          onChange={(value) => setFilter({ blur: value })}
        />
      </PanelSection>

      <PanelSection title="Speed">
        <LabeledSlider
          label="Playback speed"
          value={selected.speed}
          min={0.25}
          max={4}
          step={0.05}
          format={(value) => `${value.toFixed(2)}x`}
          onChange={(value) => updateClip(selected.id, { speed: value })}
        />
      </PanelSection>

      {selected.kind !== "text" && (
        <PanelSection title="Frame">
          <Button
            variant="outline"
            onClick={reframe}
            className="h-9 w-full border-white/15 bg-white/[0.03] text-white/80 hover:bg-white/10 hover:text-white"
          >
            <Wand2 className="size-4" />
            Smart reframe to fill
          </Button>
        </PanelSection>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Filters                                                             */
/* ------------------------------------------------------------------ */

const LOOKS: { key: string; label: string; filter: ClipFilter; swatch: string }[] =
  [
    {
      key: "original",
      label: "Original",
      filter: { brightness: 1, contrast: 1, saturation: 1, blur: 0 },
      swatch: "linear-gradient(135deg,#3f3f46,#a1a1aa)",
    },
    {
      key: "vivid",
      label: "Vivid",
      filter: { brightness: 1.05, contrast: 1.18, saturation: 1.45, blur: 0 },
      swatch: "linear-gradient(135deg,#fb923c,#ec4899)",
    },
    {
      key: "warm",
      label: "Warm",
      filter: { brightness: 1.06, contrast: 1.02, saturation: 1.12, blur: 0 },
      swatch: "linear-gradient(135deg,#fcd34d,#fb923c)",
    },
    {
      key: "cool",
      label: "Cool",
      filter: { brightness: 1.02, contrast: 1.08, saturation: 1.05, blur: 0 },
      swatch: "linear-gradient(135deg,#008fba,#3764db)",
    },
    {
      key: "mono",
      label: "Mono",
      filter: { brightness: 1, contrast: 1.18, saturation: 0, blur: 0 },
      swatch: "linear-gradient(135deg,#e5e7eb,#374151)",
    },
    {
      key: "noir",
      label: "Noir",
      filter: { brightness: 0.92, contrast: 1.45, saturation: 0, blur: 0 },
      swatch: "linear-gradient(135deg,#111827,#6b7280)",
    },
    {
      key: "faded",
      label: "Faded",
      filter: { brightness: 1.1, contrast: 0.88, saturation: 0.78, blur: 0 },
      swatch: "linear-gradient(135deg,#cbd5e1,#94a3b8)",
    },
    {
      key: "film",
      label: "Film",
      filter: { brightness: 0.98, contrast: 1.12, saturation: 0.85, blur: 0 },
      swatch: "linear-gradient(135deg,#78350f,#d97706)",
    },
    {
      key: "dream",
      label: "Dream",
      filter: { brightness: 1.08, contrast: 0.94, saturation: 1.2, blur: 1.4 },
      swatch: "linear-gradient(135deg,#c4b5fd,#f9a8d4)",
    },
    {
      key: "punch",
      label: "Punch",
      filter: { brightness: 1.02, contrast: 1.32, saturation: 1.28, blur: 0 },
      swatch: "linear-gradient(135deg,#3764db,#009db5)",
    },
  ];

function FiltersPanel() {
  const { selected, updateClip } = useStudio();

  if (!selected) {
    return (
      <EmptyHint text="Select a clip on the timeline to give it a look." />
    );
  }

  const apply = (filter: ClipFilter) => updateClip(selected.id, { filter });

  const active = LOOKS.find((look) =>
    (["brightness", "contrast", "saturation", "blur"] as const).every(
      (key) => Math.abs(look.filter[key] - selected.filter[key]) < 0.001,
    ),
  );

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-3 gap-2">
        {LOOKS.map((look) => (
          <button
            key={look.key}
            type="button"
            onClick={() => apply(look.filter)}
            className={cn(
              "group relative overflow-hidden rounded-xl border transition",
              active?.key === look.key
                ? "border-[#3764db] ring-1 ring-[#3764db]/60"
                : "border-white/10 hover:border-white/30",
            )}
          >
            <span
              className="block aspect-square w-full"
              style={{ background: look.swatch }}
            />
            <span className="absolute inset-x-0 bottom-0 bg-black/55 py-1 text-[10px] font-medium text-white">
              {look.label}
            </span>
          </button>
        ))}
      </div>
      <Button
        variant="outline"
        onClick={() => apply(defaultFilter())}
        className="h-9 w-full border-white/15 bg-white/[0.03] text-white/80 hover:bg-white/10 hover:text-white"
      >
        Reset look
      </Button>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Container                                                           */
/* ------------------------------------------------------------------ */

export const TAB_ICONS: Record<string, typeof Film> = {
  media: ImageIcon,
  audio: Music4,
  text: Type,
  effects: Sparkles,
  filters: Palette,
  ai: Bot,
};

export function StudioPanel() {
  const { tab } = useStudio();
  const hint = useMemo(() => {
    switch (tab) {
      case "media":
        return "Your clips and images";
      case "audio":
        return "Music, voice and sound";
      case "text":
        return "Titles, captions and stickers";
      case "effects":
        return "Adjust and animate";
      case "filters":
        return "Looks and colour";
      default:
        return "Generate, caption, lip-sync";
    }
  }, [tab]);

  return (
    <aside className="flex w-[318px] shrink-0 flex-col border-r border-white/10 bg-[#14182a]">
      <div className="border-b border-white/10 px-4 py-3">
        <h2 className="text-sm font-semibold capitalize text-white">{tab}</h2>
        <p className="text-[11px] text-white/40">{hint}</p>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto p-4">
        {tab === "media" && <MediaPanel />}
        {tab === "audio" && <AudioPanel />}
        {tab === "text" && <TextPanel />}
        {tab === "effects" && <EffectsPanel />}
        {tab === "filters" && <FiltersPanel />}
        {tab === "ai" && <AiPanel />}
      </div>
    </aside>
  );
}
