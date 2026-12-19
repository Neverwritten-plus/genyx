"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  Clapperboard,
  Cpu,
  Download,
  ExternalLink,
  Film,
  ImagePlus,
  Loader2,
  Play,
  Sparkles,
  TriangleAlert,
  Wand2,
  X,
} from "lucide-react";
import { toast } from "sonner";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

type Status = "idle" | "loading" | "done" | "error";

interface TrainingStage {
  running: boolean;
  step: number;
  loss: number | null;
  elapsed?: number;
}

interface HoneyState {
  ready: boolean;
  vaeCheckpoint: boolean;
  diffusionCheckpoint: boolean;
  training?: {
    vae?: TrainingStage;
    diffusion?: TrainingStage;
  };
}

const SUGGESTIONS = [
  "A basketball player dunks at the hoop, slow motion",
  "A golden retriever runs through a field at sunset",
  "A chef flips a pancake in a bright kitchen",
  "A city street at night, neon reflections in the rain",
];

function formatBytes(bytes: number): string {
  if (!bytes) return "";
  const mb = bytes / (1024 * 1024);
  return mb >= 1 ? `${mb.toFixed(1)} MB` : `${Math.round(bytes / 1024)} KB`;
}

function FieldLabel({
  htmlFor,
  children,
  value,
}: {
  htmlFor: string;
  children: React.ReactNode;
  value?: React.ReactNode;
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <Label htmlFor={htmlFor} className="text-sm font-medium">
        {children}
      </Label>
      {value !== undefined && (
        <span className="rounded-md bg-muted/60 px-1.5 py-0.5 text-xs tabular-nums text-muted-foreground">
          {value}
        </span>
      )}
    </div>
  );
}

export function GenyxStudio() {
  const [prompt, setPrompt] = useState("");
  const [steps, setSteps] = useState(50);
  const [guidance, setGuidance] = useState(3);
  const [seed, setSeed] = useState(0);
  const [duration, setDuration] = useState(3);
  const [segments, setSegments] = useState(1);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoBytes, setVideoBytes] = useState(0);
  const [model, setModel] = useState<HoneyState | null>(null);
  const [gate, setGate] = useState<{ passed: boolean; checks: number } | null>(
    null,
  );
  const [dialogue, setDialogue] = useState("");
  const [speech, setSpeech] = useState<{ seconds: number; note: string } | null>(
    null,
  );
  const [sourceImage, setSourceImage] = useState<string | null>(null);
  const [strength, setStrength] = useState(0.7);
  const fileInput = useRef<HTMLInputElement | null>(null);

  const pickImage = useCallback((file: File | undefined) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      toast.error("That file is not an image.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => setSourceImage(String(reader.result));
    reader.onerror = () => toast.error("The image could not be read.");
    reader.readAsDataURL(file);
  }, []);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/genyx/status")
      .then((response) => response.json())
      .then((data: HoneyState) => {
        if (!cancelled) setModel(data);
      })
      .catch(() => {
        if (!cancelled) {
          setModel({ ready: false, vaeCheckpoint: false, diffusionCheckpoint: false });
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  const generate = useCallback(async () => {
    if (prompt.trim().length === 0) {
      setError("Write a prompt first.");
      setStatus("error");
      return;
    }

    setError(null);
    setStatus("loading");
    setGate(null);
    setSpeech(null);

    const fps = 12;
    const frames = Math.min(Math.max(Math.round(duration * fps), 8), 64);

    try {
      const response = await fetch("/api/genyx", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: prompt.trim(),
          steps,
          guidance,
          seed,
          frames,
          fps,
          dialogue: dialogue.trim(),
          segments,
          image: sourceImage ?? "",
          strength,
        }),
      });

      if (!response.ok) {
        const payload = await response.json().catch(() => null);
        throw new Error(payload?.error ?? `The model returned ${response.status}.`);
      }

      const blob = await response.blob();
      if (videoUrl) URL.revokeObjectURL(videoUrl);
      const url = URL.createObjectURL(blob);
      setVideoUrl(url);
      setVideoBytes(blob.size);
      const checks = Number(response.headers.get("X-Honey-Checks") ?? "0");
      const passed = response.headers.get("X-Honey-Gate") === "passed";
      setGate(checks > 0 ? { passed, checks } : null);

      const seconds = Number(response.headers.get("X-Honey-Speech") ?? "0");
      const note = response.headers.get("X-Honey-Lip-Sync") ?? "";
      setSpeech(seconds > 0 ? { seconds, note } : null);
      setStatus("done");
      toast.success(passed ? "Video ready" : "Video ready (gate warnings)");
    } catch (err) {
      const message = err instanceof Error ? err.message : "Sampling failed.";
      setError(message);
      setStatus("error");
      toast.error(message);
    }
  }, [
    prompt,
    steps,
    guidance,
    seed,
    duration,
    videoUrl,
    dialogue,
    segments,
    sourceImage,
    strength,
  ]);

  const isLoading = status === "loading";
  const modelMissing = model !== null && !model.ready;
  const training = model?.training;
  const trainingRunning = Boolean(training?.vae?.running || training?.diffusion?.running);
  const trainingLine = trainingRunning
    ? [
        training?.vae?.running
          ? `the autoencoder is at step ${training.vae.step}`
          : null,
        training?.diffusion?.running
          ? `the diffusion model is at step ${training.diffusion.step}`
          : null,
      ]
        .filter(Boolean)
        .join(" and ")
    : null;

  return (
    <div className="grid w-full gap-6 lg:grid-cols-[minmax(0,1.55fr)_minmax(320px,1fr)] lg:items-start">
      {/* ---------------------------------------------------------------- */}
      {/* Preview                                                          */}
      {/* ---------------------------------------------------------------- */}
      <section className="animate-rise flex flex-col gap-3 lg:sticky lg:top-8">
        <div className="flex flex-wrap items-center justify-between gap-2 px-1">
          <div className="flex items-center gap-2">
            <span className="grid size-8 place-items-center rounded-lg bg-primary/10 text-primary">
              <Film className="size-4" aria-hidden />
            </span>
            <div>
              <h2 className="text-sm font-semibold leading-tight">Preview</h2>
              <p className="text-xs text-muted-foreground">
                Every frame synthesised from your prompt.
              </p>
            </div>
          </div>
          {status === "done" ? (
            <Badge className="gap-1 bg-emerald-500/12 text-emerald-600 dark:text-emerald-400">
              <span className="size-1.5 rounded-full bg-current" />
              Ready
            </Badge>
          ) : isLoading ? (
            <Badge variant="secondary" className="gap-1">
              <Loader2 className="size-3 animate-spin" />
              Rendering
            </Badge>
          ) : (
            <Badge variant="secondary">Idle</Badge>
          )}
        </div>

        <div className="stage relative aspect-video w-full overflow-hidden rounded-3xl">
          {videoUrl ? (
            <video
              src={videoUrl}
              controls
              playsInline
              className="size-full object-contain"
            />
          ) : (
            <div className="flex size-full flex-col items-center justify-center gap-4 px-6 text-center">
              <div
                className={cn(
                  "grid size-16 place-items-center rounded-full border border-white/10 bg-white/5 text-white/50",
                  isLoading && "animate-pulse",
                )}
              >
                {isLoading ? (
                  <Loader2 className="size-7 animate-spin" />
                ) : (
                  <Clapperboard className="size-7" />
                )}
              </div>
              <div className="space-y-1">
                <p className="text-sm font-medium text-white/90">
                  {isLoading ? "Generating frames…" : "Your clip appears here"}
                </p>
                <p className="max-w-xs text-xs leading-relaxed text-white/50">
                  {isLoading
                    ? "Sampling the diffusion process on CPU — this can take a moment."
                    : "Describe a scene and press Generate. Start with a suggestion."}
                </p>
              </div>
            </div>
          )}
        </div>

        {isLoading && (
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
            <div className="animate-shimmer h-full w-full rounded-full bg-gradient-to-r from-primary/20 via-primary to-primary/20" />
          </div>
        )}

        {(gate || speech) && (
          <div className="flex flex-wrap gap-2">
            {gate && (
              <span
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs",
                  gate.passed
                    ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
                    : "bg-[#8c45cf]/10 text-[#6338e0] dark:text-[#c4b5fd]",
                )}
              >
                <Sparkles className="size-3" aria-hidden />
                {gate.passed ? "Quality gate passed" : "Gate flagged"} · {gate.checks}{" "}
                checks
              </span>
            )}
            {speech && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-primary/10 px-2.5 py-1 text-xs text-primary">
                <Wand2 className="size-3" aria-hidden />
                Dialogue {speech.seconds.toFixed(2)}s · lip-sync approximate
              </span>
            )}
          </div>
        )}

        {status === "error" && error && (
          <Alert variant="destructive">
            <TriangleAlert className="size-4" />
            <AlertTitle>Generation failed</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}

        {videoUrl && (
          <div className="surface-raised flex flex-wrap items-center justify-between gap-3 rounded-xl p-3">
            <div className="flex min-w-0 items-center gap-2 text-xs text-muted-foreground">
              <Film className="size-4 shrink-0" aria-hidden />
              <span className="truncate">
                genyx-video.mp4{videoBytes ? ` · ${formatBytes(videoBytes)}` : ""}
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              <Button asChild size="sm">
                <a href={videoUrl} download="genyx-video.mp4">
                  <Download className="size-4" />
                  Download
                </a>
              </Button>
              <Button variant="outline" size="sm" asChild>
                <a href={videoUrl} target="_blank" rel="noreferrer">
                  <ExternalLink className="size-4" />
                  Open
                </a>
              </Button>
            </div>
          </div>
        )}
      </section>

      {/* ---------------------------------------------------------------- */}
      {/* Controls                                                         */}
      {/* ---------------------------------------------------------------- */}
      <section className="surface-card animate-rise flex flex-col gap-5 rounded-3xl p-5 sm:p-6">
        <div className="flex items-center gap-2">
          <span className="grid size-8 place-items-center rounded-lg bg-primary/10 text-primary">
            <Cpu className="size-4" aria-hidden />
          </span>
          <div>
            <h2 className="text-sm font-semibold leading-tight">Generate</h2>
            <p className="text-xs text-muted-foreground">
              One prompt, one clip, every frame from scratch.
            </p>
          </div>
        </div>

        {modelMissing && (
          <Alert>
            <TriangleAlert className="size-4" />
            <AlertTitle>
              {trainingRunning ? "Still training" : "Weights not found"}
            </AlertTitle>
            <AlertDescription>
              {trainingRunning ? (
                <>
                  GENYX is being trained on this machine right now
                  {trainingLine ? ` — ${trainingLine}.` : "."} The clip can be
                  sampled as soon as the stages finish.
                </>
              ) : (
                <>
                  {model.vaeCheckpoint
                    ? "The diffusion checkpoint is missing."
                    : "The autoencoder checkpoint is missing."}{" "}
                  Train the stages with the scripts in{" "}
                  <code className="font-mono text-xs">genyx/</code>, then reload
                  this page.
                </>
              )}
            </AlertDescription>
          </Alert>
        )}

        <div className="composer space-y-3 rounded-2xl p-3">
          <Label htmlFor="genyx-prompt" className="sr-only">
            Describe your scene
          </Label>
          <Textarea
            id="genyx-prompt"
            value={prompt}
            onChange={(event) => {
              setPrompt(event.target.value);
              if (status === "error") {
                setStatus("idle");
                setError(null);
              }
            }}
            onKeyDown={(event) => {
              if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
                event.preventDefault();
                if (!isLoading) void generate();
              }
            }}
            placeholder="A basketball player dunks at the hoop, wide shot, slow motion"
            rows={4}
            className="min-h-24 resize-none border-0 bg-transparent px-1 text-base shadow-none focus-visible:ring-0 dark:bg-transparent"
          />
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/70 pt-3">
            <span className="text-[11px] text-muted-foreground">
              ⌘/Ctrl + Enter to generate
            </span>
            <Button
              size="sm"
              className="rounded-full px-4"
              onClick={generate}
              disabled={isLoading}
            >
              {isLoading ? (
                <>
                  <Loader2 className="size-4 animate-spin" />
                  Generating
                </>
              ) : (
                <>
                  <Play className="size-4" />
                  {sourceImage ? "Animate" : "Generate"}
                </>
              )}
            </Button>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {SUGGESTIONS.map((suggestion) => (
              <button
                key={suggestion}
                type="button"
                onClick={() => setPrompt(suggestion)}
                disabled={isLoading}
                className="rounded-full border border-[var(--glass-border)] bg-[var(--glass)] px-2.5 py-1 text-left text-[11px] text-muted-foreground backdrop-blur-md transition-colors hover:border-primary/40 hover:bg-primary/10 hover:text-foreground disabled:opacity-50"
              >
                {suggestion.length > 34
                  ? `${suggestion.slice(0, 34)}…`
                  : suggestion}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-2">
          <FieldLabel htmlFor="genyx-image">Start from an image (optional)</FieldLabel>
          {sourceImage ? (
            <div className="relative overflow-hidden rounded-xl border border-border">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={sourceImage}
                alt="The frame the clip will start from"
                className="max-h-40 w-full object-contain"
              />
              <Button
                type="button"
                variant="secondary"
                size="icon"
                className="absolute right-2 top-2"
                onClick={() => {
                  setSourceImage(null);
                  if (fileInput.current) fileInput.current.value = "";
                }}
                disabled={isLoading}
                aria-label="Remove the image"
              >
                <X className="size-4" />
              </Button>
            </div>
          ) : (
            <Button
              type="button"
              variant="outline"
              className="h-24 w-full border-dashed text-muted-foreground hover:border-primary/50 hover:bg-primary/5 hover:text-foreground"
              onClick={() => fileInput.current?.click()}
              disabled={isLoading}
            >
              <span className="flex flex-col items-center gap-1.5">
                <ImagePlus className="size-5" />
                <span className="text-sm font-medium">Upload a frame</span>
                <span className="text-xs">PNG or JPG · optional</span>
              </span>
            </Button>
          )}
          <input
            ref={fileInput}
            id="genyx-image"
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(event) => pickImage(event.target.files?.[0])}
          />
          {sourceImage && (
            <div className="space-y-3 pt-1">
              <FieldLabel htmlFor="genyx-strength" value={strength.toFixed(2)}>
                How much it may change
              </FieldLabel>
              <Slider
                id="genyx-strength"
                min={0.2}
                max={0.95}
                step={0.05}
                value={[strength]}
                onValueChange={([value]) => setStrength(value)}
                disabled={isLoading}
              />
              <p className="text-xs text-muted-foreground">
                Low keeps the frame close to the upload; high lets the prompt
                move it further.
              </p>
            </div>
          )}
        </div>

        <div className="space-y-2">
          <FieldLabel htmlFor="genyx-dialogue">Dialogue (optional)</FieldLabel>
          <Textarea
            id="genyx-dialogue"
            value={dialogue}
            onChange={(event) => setDialogue(event.target.value)}
            placeholder="You should have left when you had the chance."
            rows={2}
            className="resize-none text-base"
          />
          <p className="text-xs text-muted-foreground">
            The line is spoken over the clip and the mouth follows the speech —
            an approximation of lip-sync, not phoneme alignment.
          </p>
        </div>

        <div className="space-y-3">
          <FieldLabel htmlFor="genyx-duration" value={`${duration}s`}>
            Duration
          </FieldLabel>
          <Slider
            id="genyx-duration"
            min={1}
            max={5}
            step={1}
            value={[duration]}
            onValueChange={([value]) => setDuration(value)}
            disabled={isLoading}
          />
        </div>

        <Collapsible className="group space-y-3">
          <CollapsibleTrigger asChild>
            <button
              type="button"
              className="flex w-full items-center justify-between rounded-xl border border-[var(--glass-border)] bg-[var(--glass)] px-3 py-2 text-sm font-medium backdrop-blur-md transition-colors hover:bg-accent/50"
            >
              Fine controls
              <ChevronDown className="size-4 text-muted-foreground transition-transform group-data-[state=open]:rotate-180" />
            </button>
          </CollapsibleTrigger>
          <CollapsibleContent className="space-y-4 pt-1">
            <div className="space-y-3">
              <FieldLabel htmlFor="genyx-steps" value={steps}>
                Sampling steps
              </FieldLabel>
              <Slider
                id="genyx-steps"
                min={10}
                max={150}
                step={5}
                value={[steps]}
                onValueChange={([value]) => setSteps(value)}
                disabled={isLoading}
              />
            </div>

            <div className="space-y-3">
              <FieldLabel htmlFor="genyx-guidance" value={guidance.toFixed(1)}>
                Prompt adherence
              </FieldLabel>
              <Slider
                id="genyx-guidance"
                min={1}
                max={8}
                step={0.5}
                value={[guidance]}
                onValueChange={([value]) => setGuidance(value)}
                disabled={isLoading}
              />
            </div>

            <div className="space-y-3">
              <FieldLabel htmlFor="genyx-segments" value={segments}>
                Segments
              </FieldLabel>
              <Slider
                id="genyx-segments"
                min={1}
                max={6}
                step={1}
                value={[segments]}
                onValueChange={([value]) => setSegments(value)}
                disabled={isLoading}
              />
              <p className="text-xs text-muted-foreground">
                More than one segment samples the shot in parts and dissolves
                them together; the join is measured and reported.
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="genyx-seed" className="text-sm font-medium">
                Seed
              </Label>
              <Input
                id="genyx-seed"
                type="number"
                inputMode="numeric"
                value={seed}
                onChange={(event) => setSeed(Number(event.target.value) || 0)}
                disabled={isLoading}
              />
            </div>
          </CollapsibleContent>
        </Collapsible>

      </section>
    </div>
  );
}
