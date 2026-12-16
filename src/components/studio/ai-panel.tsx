"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Captions,
  Cpu,
  Dices,
  Loader2,
  Mic,
  Play,
  Sparkles,
  Video,
  Wifi,
} from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { generationSize, makeTextClip } from "@/lib/editor";
import { cn } from "@/lib/utils";

import { assetFromBlob } from "./files";
import { useStudio } from "./studio-context";

type Mode = "video" | "core" | "captions" | "lipsync" | "worker";

const MODES: { key: Mode; label: string; icon: typeof Video }[] = [
  { key: "video", label: "Video", icon: Video },
  { key: "core", label: "Core", icon: Cpu },
  { key: "captions", label: "Captions", icon: Captions },
  { key: "lipsync", label: "Lip sync", icon: Mic },
  { key: "worker", label: "Worker", icon: Wifi },
];

function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <span className="block text-[11px] font-medium text-white/60">{label}</span>
      {children}
      {hint ? <span className="block text-[10px] text-white/35">{hint}</span> : null}
    </div>
  );
}

const inputClass =
  "w-full rounded-xl border border-white/10 bg-black/40 px-3 py-2 text-xs text-white placeholder:text-white/25 outline-none transition focus:border-[#22d3ee]/70 focus:ring-1 focus:ring-[#22d3ee]/40";

/* ------------------------------------------------------------------ */
/* Text to video                                                       */
/* ------------------------------------------------------------------ */

function VideoTool({
  workerUrl,
  onWorkerUrl,
}: {
  workerUrl: string;
  onWorkerUrl: (value: string) => void;
}) {
  const { addAsset, addAssetToTimeline, project } = useStudio();
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [steps, setSteps] = useState(24);
  const [guidance, setGuidance] = useState(5);
  const [seed, setSeed] = useState(0);
  const [useWorker, setUseWorker] = useState(false);
  const [busy, setBusy] = useState(false);
  const [stage, setStage] = useState<string | null>(null);

  // The project can be bigger than the model can sample, so the request is
  // scaled down to a size the sampler can do and the clip is fitted back
  // into the project when it lands on the timeline.
  const size = generationSize(project.width, project.height);

  const run = useCallback(async () => {
    if (!prompt.trim()) {
      toast.error("Write a prompt first.");
      return;
    }
    setBusy(true);
    setStage(useWorker ? "Asking the worker…" : "Sampling the model…");
    try {
      const blob = await generateClip({
        prompt,
        negative,
        steps,
        guidance,
        seed,
        useWorker,
        workerUrl,
        width: size.width,
        height: size.height,
        onStage: setStage,
      });
      const asset = await assetFromBlob(blob, "honey-ai.mp4", "video");
      addAsset(asset);
      addAssetToTimeline(asset);
      toast.success("Clip generated and added to the timeline");
    } catch (error) {
      const message = error instanceof Error ? error.message : "Generation failed.";
      toast.error(message);
    } finally {
      setBusy(false);
      setStage(null);
    }
  }, [
    addAsset,
    addAssetToTimeline,
    guidance,
    negative,
    project.height,
    project.width,
    prompt,
    seed,
    steps,
    useWorker,
    workerUrl,
  ]);

  return (
    <div className="space-y-4">
      <Field label="Prompt" hint="Describe the shot, camera move and lighting.">
        <textarea
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
          rows={4}
          placeholder="A slow push-in on a lighthouse at dawn, cinematic, soft mist"
          className={cn(inputClass, "resize-y leading-relaxed")}
        />
      </Field>

      <p className="-mt-2 text-[10px] leading-relaxed text-white/35">
        Sampled at {size.width}×{size.height}, the size the model can do on a
        free GPU, then fitted into the {project.width}×{project.height} project.
      </p>

      <Field label="Negative prompt">
        <input
          value={negative}
          onChange={(event) => setNegative(event.target.value)}
          placeholder="blurry, distorted, watermark"
          className={inputClass}
        />
      </Field>

      <div className="grid grid-cols-2 gap-3">
        <Field label="Steps">
          <div className="flex items-center gap-2">
            <Slider
              value={[steps]}
              min={4}
              max={60}
              step={1}
              onValueChange={([value]) => setSteps(value)}
              className="[&_[data-slot=slider-track]]:bg-white/10 [&_[data-slot=slider-range]]:bg-[#22d3ee]"
            />
            <span className="w-6 shrink-0 text-right font-mono text-[11px] tabular-nums text-white/70">
              {steps}
            </span>
          </div>
        </Field>
        <Field label="Guidance">
          <div className="flex items-center gap-2">
            <Slider
              value={[guidance]}
              min={1}
              max={12}
              step={0.5}
              onValueChange={([value]) => setGuidance(value)}
              className="[&_[data-slot=slider-track]]:bg-white/10 [&_[data-slot=slider-range]]:bg-[#22d3ee]"
            />
            <span className="w-6 shrink-0 text-right font-mono text-[11px] tabular-nums text-white/70">
              {guidance.toFixed(1)}
            </span>
          </div>
        </Field>
      </div>

      <Field label="Seed">
        <div className="flex items-center gap-2">
          <input
            value={seed}
            onChange={(event) => setSeed(Number(event.target.value) || 0)}
            className={inputClass}
            inputMode="numeric"
          />
      <Button
            variant="outline"
            size="icon"
            onClick={() => setSeed(Math.floor(Math.random() * 999999))}
            className="shrink-0 border-white/15 bg-white/[0.03] text-white/70 hover:bg-white/10 hover:text-white"
            aria-label="Random seed"
          >
            <Dices className="size-4" />
          </Button>
        </div>
      </Field>

      <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.03] p-2.5">
        <Wifi className="size-4 shrink-0 text-white/50" />
        <span className="text-[11px] text-white/70">Run on my GPU worker</span>
        <button
          type="button"
          onClick={() => setUseWorker((current) => !current)}
          className={cn(
            "ml-auto relative h-5 w-9 rounded-full transition",
            useWorker ? "bg-[#22d3ee]" : "bg-white/15",
          )}
          aria-pressed={useWorker}
          aria-label="Use the remote worker"
        >
          <span
            className={cn(
              "absolute top-0.5 size-4 rounded-full bg-black transition-all",
              useWorker ? "left-4.5" : "left-0.5",
            )}
          />
        </button>
      </div>

      {useWorker && (
        <Field
          label="Worker URL"
          hint="The tunnel URL printed by the Colab or Kaggle notebook."
        >
          <input
            value={workerUrl}
            onChange={(event) => onWorkerUrl(event.target.value)}
            placeholder="https://xxxx.trycloudflare.com"
            className={inputClass}
          />
        </Field>
      )}

      <Button
        onClick={() => void run()}
        disabled={busy}
        className="h-10 w-full bg-[#22d3ee] text-black hover:bg-[#22d3ee]/90"
      >
        {busy ? (
          <Loader2 className="size-4 animate-spin" />
        ) : (
          <Sparkles className="size-4" />
        )}
        {busy ? stage ?? "Working…" : "Generate clip"}
      </Button>
    </div>
  );
}

async function generateClip({
  prompt,
  negative,
  steps,
  guidance,
  seed,
  useWorker,
  workerUrl,
  width,
  height,
  onStage,
}: {
  prompt: string;
  negative: string;
  steps: number;
  guidance: number;
  seed: number;
  useWorker: boolean;
  workerUrl: string;
  width: number;
  height: number;
  onStage: (stage: string) => void;
}): Promise<Blob> {
  if (!useWorker) {
    const response = await fetch("/api/honey-vision", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        negativePrompt: negative,
        steps,
        guidance,
        seed,
        quality: "standard",
      }),
    });
    if (!response.ok) {
      const payload = (await response.json().catch(() => null)) as {
        error?: string;
      } | null;
      throw new Error(payload?.error ?? `The model returned ${response.status}.`);
    }
    return response.blob();
  }

  const url = workerUrl.trim();
  if (!url) {
    throw new Error("Paste the worker URL first.");
  }

  const submitted = await fetch("/api/honey-vision/colab", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt,
      negativePrompt: negative,
      steps,
      guidance,
      seed,
      width,
      height,
      url,
    }),
  });
  const started = (await submitted.json().catch(() => null)) as {
    jobId?: string;
    error?: string;
  } | null;
  if (!submitted.ok || !started?.jobId) {
    throw new Error(started?.error ?? "The worker did not accept the job.");
  }

  const jobId = started.jobId;
  for (let attempt = 0; attempt < 180; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 3000));
    const statusResponse = await fetch(
      `/api/honey-vision/colab?url=${encodeURIComponent(url)}&job=${encodeURIComponent(jobId)}`,
      { cache: "no-store" },
    );
    const statusData = (await statusResponse.json().catch(() => null)) as {
      status?: string;
      error?: string;
    } | null;
    if (!statusResponse.ok) {
      throw new Error(
        statusData?.error ?? `Lost contact with the worker (${statusResponse.status}).`,
      );
    }
    if (statusData?.status === "failed") {
      throw new Error(statusData.error || "The job failed on the worker.");
    }
    if (statusData?.status === "completed") {
      onStage("Fetching the clip…");
      const clipResponse = await fetch(
        `/api/honey-vision/colab?url=${encodeURIComponent(url)}&job=${encodeURIComponent(jobId)}&clip=1`,
        { cache: "no-store" },
      );
      if (!clipResponse.ok) {
        throw new Error("The worker could not return the clip.");
      }
      return clipResponse.blob();
    }
  }
  throw new Error("The worker did not finish in time.");
}

/* ------------------------------------------------------------------ */
/* Captions                                                            */
/* ------------------------------------------------------------------ */

function CaptionsTool() {
  const { addClip, duration } = useStudio();
  const [script, setScript] = useState("");
  const [size, setSize] = useState(0.045);
  const [color, setColor] = useState("#ffffff");
  const [bold, setBold] = useState(false);
  const [place, setPlace] = useState<"top" | "middle" | "bottom">("bottom");

  const lines = useMemo(
    () =>
      script
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean),
    [script],
  );

  const apply = useCallback(() => {
    if (lines.length === 0) {
      toast.error("Write at least one caption line.");
      return;
    }
    const total = Math.max(duration, lines.length * 1.6);
    const per = total / lines.length;
    const y = place === "top" ? -0.34 : place === "middle" ? 0 : 0.36;

    lines.forEach((line, index) => {
      // "start | end | text" wins when the timestamps are present.
      const parts = line.split("|").map((part) => part.trim());
      const hasTiming = parts.length >= 3 && !Number.isNaN(Number(parts[0]));
      const start = hasTiming ? Number(parts[0]) : index * per;
      const durationOfLine = hasTiming
        ? Math.max(0.6, Number(parts[1]) - Number(parts[0]))
        : per;
      const text = hasTiming ? parts.slice(2).join(" | ") : line;

      const clip = makeTextClip(start, text);
      clip.duration = durationOfLine;
      clip.y = y;
      clip.fontSize = size;
      clip.color = color;
      clip.bold = bold;
      clip.animation = "fade";
      addClip(clip);
    });

    toast.success(`${lines.length} caption${lines.length > 1 ? "s" : ""} added`);
  }, [addClip, bold, color, lines, place, size]);

  return (
    <div className="space-y-4">
      <Field
        label="Script"
        hint="One line per caption. Use “start | end | text” for exact timing."
      >
        <textarea
          value={script}
          onChange={(event) => setScript(event.target.value)}
          rows={6}
          placeholder={"0 | 3 | Hey, welcome back\n3 | 6 | Here is what changed"}
          className={cn(inputClass, "resize-y leading-relaxed")}
        />
      </Field>

      <Field label="Position">
        <div className="flex gap-1.5">
          {(["top", "middle", "bottom"] as const).map((option) => (
            <button
              key={option}
              type="button"
              onClick={() => setPlace(option)}
              className={cn(
                "flex-1 rounded-lg border px-2 py-1.5 text-[11px] capitalize transition",
                place === option
                  ? "border-[#22d3ee]/70 bg-[#22d3ee]/10 text-white"
                  : "border-white/10 bg-white/[0.03] text-white/60",
              )}
            >
              {option}
            </button>
          ))}
        </div>
      </Field>

      <div className="grid grid-cols-2 gap-3">
        <Field label="Size">
          <div className="flex items-center gap-2">
            <Slider
              value={[size]}
              min={0.02}
              max={0.12}
              step={0.002}
              onValueChange={([value]) => setSize(value)}
              className="[&_[data-slot=slider-track]]:bg-white/10 [&_[data-slot=slider-range]]:bg-[#22d3ee]"
            />
            <span className="w-8 shrink-0 text-right font-mono text-[11px] tabular-nums text-white/70">
              {size.toFixed(3)}
            </span>
          </div>
        </Field>
        <Field label="Colour">
          <div className="flex items-center gap-2">
            <input
              type="color"
              value={color}
              onChange={(event) => setColor(event.target.value)}
              className="h-8 w-10 cursor-pointer rounded-lg border border-white/10 bg-transparent"
            />
            <button
              type="button"
              onClick={() => setBold((current) => !current)}
              className={cn(
                "h-8 flex-1 rounded-lg border text-[11px] transition",
                bold
                  ? "border-[#22d3ee]/70 bg-[#22d3ee]/10 text-white"
                  : "border-white/10 bg-white/[0.03] text-white/60",
              )}
            >
              Bold
            </button>
          </div>
        </Field>
      </div>

      <Button
        onClick={apply}
        className="h-10 w-full bg-[#22d3ee] text-black hover:bg-[#22d3ee]/90"
      >
        <Captions className="size-4" />
        Add captions
      </Button>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Lip sync                                                            */
/* ------------------------------------------------------------------ */

function LipSyncTool() {
  const { clips, assetsMap, addAsset, addAssetToTimeline } = useStudio();
  const videoClips = useMemo(
    () =>
      clips.filter(
        (clip) =>
          clip.kind === "video" &&
          assetsMap.get(clip.assetId ?? "")?.kind === "video",
      ),
    [assetsMap, clips],
  );
  const audioClips = useMemo(
    () => clips.filter((clip) => clip.kind === "audio"),
    [clips],
  );

  const [videoId, setVideoId] = useState("");
  const [audioId, setAudioId] = useState("");
  const [strength, setStrength] = useState(0.35);
  const [busy, setBusy] = useState(false);

  const videoClip = videoClips.find((clip) => clip.id === videoId) ?? videoClips[0];
  const audioClip = audioClips.find((clip) => clip.id === audioId) ?? audioClips[0];

  const run = useCallback(async () => {
    if (!videoClip || !audioClip) {
      toast.error("Add a video clip and a voice track to the timeline first.");
      return;
    }
    const videoAsset = videoClip.assetId
      ? assetsMap.get(videoClip.assetId)
      : undefined;
    const audioAsset = audioClip.assetId
      ? assetsMap.get(audioClip.assetId)
      : undefined;
    if (!videoAsset || !audioAsset) {
      toast.error("Those clips are missing their media.");
      return;
    }

    setBusy(true);
    try {
      const form = new FormData();
      form.append("video", videoAsset.file);
      form.append("audio", audioAsset.file);
      form.append("strength", String(strength));
      const response = await fetch("/api/editor/lip-sync", {
        method: "POST",
        body: form,
      });
      if (!response.ok) {
        const payload = (await response.json().catch(() => null)) as {
          error?: string;
        } | null;
        throw new Error(payload?.error ?? "Lip sync failed.");
      }
      const blob = await response.blob();
      const asset = await assetFromBlob(blob, "honey-lipsync.mp4", "video");
      addAsset(asset);
      addAssetToTimeline(asset);
      toast.success("Lip-synced clip added");
    } catch (error) {
      const message = error instanceof Error ? error.message : "Lip sync failed.";
      toast.error(message);
    } finally {
      setBusy(false);
    }
  }, [addAsset, addAssetToTimeline, assetsMap, audioClip, strength, videoClip]);

  if (videoClips.length === 0 || audioClips.length === 0) {
    return (
      <p className="rounded-xl border border-dashed border-white/15 bg-white/[0.03] px-3 py-6 text-center text-[11px] leading-relaxed text-white/45">
        Lip sync needs one video clip and one voice track on the timeline.
      </p>
    );
  }

  return (
    <div className="space-y-4">
      <Field label="Video clip">
        <select
          value={videoClip?.id ?? ""}
          onChange={(event) => setVideoId(event.target.value)}
          className={inputClass}
        >
          {videoClips.map((clip) => (
            <option key={clip.id} value={clip.id} className="bg-[#15151b]">
              {clip.name}
            </option>
          ))}
        </select>
      </Field>
      <Field label="Voice track">
        <select
          value={audioClip?.id ?? ""}
          onChange={(event) => setAudioId(event.target.value)}
          className={inputClass}
        >
          {audioClips.map((clip) => (
            <option key={clip.id} value={clip.id} className="bg-[#15151b]">
              {clip.name}
            </option>
          ))}
        </select>
      </Field>
      <Field label="Strength" hint="How strongly the mouth follows the voice.">
        <div className="flex items-center gap-2">
          <Slider
            value={[strength]}
            min={0}
            max={1}
            step={0.05}
            onValueChange={([value]) => setStrength(value)}
            className="[&_[data-slot=slider-track]]:bg-white/10 [&_[data-slot=slider-range]]:bg-[#22d3ee]"
          />
          <span className="w-8 shrink-0 text-right font-mono text-[11px] tabular-nums text-white/70">
            {strength.toFixed(2)}
          </span>
        </div>
      </Field>
      <Button
        onClick={() => void run()}
        disabled={busy}
        className="h-10 w-full bg-[#22d3ee] text-black hover:bg-[#22d3ee]/90"
      >
        {busy ? <Loader2 className="size-4 animate-spin" /> : <Mic className="size-4" />}
        {busy ? "Syncing…" : "Sync lips"}
      </Button>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Worker                                                              */
/* ------------------------------------------------------------------ */

function WorkerTool({
  workerUrl,
  onWorkerUrl,
}: {
  workerUrl: string;
  onWorkerUrl: (value: string) => void;
}) {
  const [state, setState] = useState<{ ok: boolean; message: string } | null>(
    null,
  );
  const [busy, setBusy] = useState(false);

  const probe = useCallback(async () => {
    setBusy(true);
    try {
      const response = await fetch(
        `/api/honey-vision/colab?url=${encodeURIComponent(workerUrl.trim())}`,
        { cache: "no-store" },
      );
      const data = (await response.json().catch(() => null)) as {
        reachable?: boolean;
        device?: string;
        adapter?: boolean;
        error?: string;
      } | null;
      if (data?.reachable) {
        const adapter = data.adapter ? ", with the HONEY adapter" : "";
        setState({
          ok: true,
          message: `Worker online${data.device ? ` on ${data.device}` : ""}${adapter}.`,
        });
      } else {
        setState({ ok: false, message: data?.error ?? "The worker did not answer." });
      }
    } catch {
      setState({ ok: false, message: "Could not reach the worker." });
    } finally {
      setBusy(false);
    }
  }, [workerUrl]);

  return (
    <div className="space-y-4">
      <Field
        label="Worker URL"
        hint="Start the Colab or Kaggle notebook, then paste the tunnel URL it prints."
      >
        <input
          value={workerUrl}
          onChange={(event) => onWorkerUrl(event.target.value)}
          placeholder="https://xxxx.trycloudflare.com"
          className={inputClass}
        />
      </Field>
      <Button
        onClick={() => void probe()}
        disabled={busy || workerUrl.trim().length === 0}
        className="h-9 w-full border-white/15 bg-white/[0.03] text-white/80 hover:bg-white/10 hover:text-white"
      >
        {busy ? <Loader2 className="size-4 animate-spin" /> : <Wifi className="size-4" />}
        Check the worker
      </Button>
      <a
        href="https://www.kaggle.com/code/honeyvisionmodel/honey-vision-worker"
        target="_blank"
        rel="noreferrer"
        className="block text-center text-[10px] text-white/40 underline decoration-white/20 underline-offset-2 transition hover:text-white/70"
      >
        Run the free Kaggle GPU notebook →
      </a>
      {state && (
        <p
          className={cn(
            "rounded-xl border px-3 py-2 text-[11px] leading-relaxed",
            state.ok
              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
              : "border-rose-500/30 bg-rose-500/10 text-rose-200",
          )}
        >
          {state.message}
        </p>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* HONEY Core                                                          */
/* ------------------------------------------------------------------ */

function CoreTool() {
  const { addAsset, addAssetToTimeline } = useStudio();
  const [prompt, setPrompt] = useState("");
  const [steps, setSteps] = useState(50);
  const [guidance, setGuidance] = useState(3);
  const [seed, setSeed] = useState(0);
  const [busy, setBusy] = useState(false);
  const [core, setCore] = useState<
    | { state: "loading" }
    | { state: "ready"; diffusion: boolean; steps: number | null }
    | { state: "error"; message: string }
  >({ state: "loading" });

  useEffect(() => {
    let cancelled = false;
    fetch("/api/honey/status")
      .then((response) => response.json())
      .then(
        (data: {
          diffusionCheckpoint?: boolean;
          error?: string;
          training?: { diffusion?: { step?: number } };
        }) => {
          if (cancelled) return;
          if (data.error) {
            setCore({ state: "error", message: data.error });
            return;
          }
          const step = data.training?.diffusion?.step;
          setCore({
            state: "ready",
            diffusion: Boolean(data.diffusionCheckpoint),
            steps: typeof step === "number" ? step : null,
          });
        },
      )
      .catch(() => {
        if (!cancelled) {
          setCore({
            state: "error",
            message: "The checkpoint check could not reach the local model.",
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const run = useCallback(async () => {
    if (!prompt.trim()) {
      toast.error("Write a prompt first.");
      return;
    }
    setBusy(true);
    try {
      const response = await fetch("/api/honey", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, steps, guidance, seed }),
      });
      if (!response.ok) {
        const payload = (await response.json().catch(() => null)) as {
          error?: string;
        } | null;
        throw new Error(payload?.error ?? `The sampler returned ${response.status}.`);
      }
      const blob = await response.blob();
      const asset = await assetFromBlob(blob, "honey-core.mp4", "video");
      addAsset(asset);
      addAssetToTimeline(asset);
      toast.success("HONEY Core clip generated and added to the timeline");
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Generation failed.",
      );
    } finally {
      setBusy(false);
    }
  }, [addAsset, addAssetToTimeline, guidance, prompt, seed, steps]);

  return (
    <div className="space-y-4">
      <Field
        label="Prompt"
        hint="A caption for the from-scratch model. It was trained on action classes, so name the action."
      >
        <textarea
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
          rows={3}
          placeholder="Basketball dunk"
          className={cn(inputClass, "resize-y leading-relaxed")}
        />
      </Field>

      <div className="grid grid-cols-2 gap-3">
        <Field label="Steps">
          <div className="flex items-center gap-2">
            <Slider
              value={[steps]}
              min={10}
              max={200}
              step={1}
              onValueChange={([value]) => setSteps(value)}
              className="[&_[data-slot=slider-track]]:bg-white/10 [&_[data-slot=slider-range]]:bg-[#22d3ee]"
            />
            <span className="w-6 shrink-0 text-right font-mono text-[11px] tabular-nums text-white/70">
              {steps}
            </span>
          </div>
        </Field>
        <Field label="Guidance">
          <div className="flex items-center gap-2">
            <Slider
              value={[guidance]}
              min={1}
              max={10}
              step={0.5}
              onValueChange={([value]) => setGuidance(value)}
              className="[&_[data-slot=slider-track]]:bg-white/10 [&_[data-slot=slider-range]]:bg-[#22d3ee]"
            />
            <span className="w-6 shrink-0 text-right font-mono text-[11px] tabular-nums text-white/70">
              {guidance.toFixed(1)}
            </span>
          </div>
        </Field>
      </div>

      <Field label="Seed">
        <input
          value={seed}
          onChange={(event) => setSeed(Number(event.target.value) || 0)}
          className={inputClass}
          inputMode="numeric"
        />
      </Field>

      <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2 text-[10px] text-white/50">
        {core.state === "loading" ? (
          <>
            <Loader2 className="size-3 animate-spin" />
            Checking the local checkpoints…
          </>
        ) : core.state === "error" ? (
          <>
            <Dices className="size-3 shrink-0 text-amber-300" />
            <span className="text-amber-200/80">{core.message}</span>
          </>
        ) : core.diffusion ? (
          <>
            <span className="size-1.5 shrink-0 rounded-full bg-emerald-400" />
            Diffusion checkpoint found locally
            {core.steps ? ` — ${core.steps.toLocaleString()} steps` : ""}.
          </>
        ) : (
          <>
            <span className="size-1.5 shrink-0 rounded-full bg-amber-300" />
            No diffusion checkpoint yet. Train it on Kaggle, then copy it into
            honey/checkpoints.
          </>
        )}
      </div>

      <Button
        onClick={() => void run()}
        disabled={busy || !prompt.trim()}
        className="h-9 w-full bg-[#22d3ee] text-black hover:bg-[#67e8f9]"
      >
        {busy ? <Loader2 className="size-4 animate-spin" /> : <Cpu className="size-4" />}
        {busy ? "Sampling on the CPU…" : "Generate with HONEY Core"}
      </Button>

      <p className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2 text-[10px] leading-relaxed text-white/45">
        HONEY Core is the model built from scratch in this repository: a 3D
        U-Net with a video VAE and classifier-free guidance. The current run
        trains on every UCF-101 action class with 5% of the clips held out, so
        the scores it reports describe videos it has never seen. It is small,
        slow on a CPU and honest about what it learned — a research preview,
        not a product model. The Video tab runs the open-weight foundation
        instead.
      </p>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Panel                                                               */
/* ------------------------------------------------------------------ */

export function AiPanel() {
  const [mode, setMode] = useState<Mode>("video");
  const [workerUrl, setWorkerUrl] = useState("");

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-1 rounded-xl bg-white/[0.04] p-1">
        {MODES.map((option) => (
          <button
            key={option.key}
            type="button"
            onClick={() => setMode(option.key)}
            className={cn(
              "flex min-w-[74px] flex-1 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg px-2 py-1.5 text-[11px] font-medium transition",
              mode === option.key
                ? "bg-white/15 text-white"
                : "text-white/50 hover:text-white/80",
            )}
          >
            <option.icon className="size-3.5" />
            {option.label}
          </button>
        ))}
      </div>

      {mode === "video" && (
        <VideoTool workerUrl={workerUrl} onWorkerUrl={setWorkerUrl} />
      )}
      {mode === "core" && <CoreTool />}
      {mode === "captions" && <CaptionsTool />}
      {mode === "lipsync" && <LipSyncTool />}
      {mode === "worker" && (
        <WorkerTool workerUrl={workerUrl} onWorkerUrl={setWorkerUrl} />
      )}
    </div>
  );
}
