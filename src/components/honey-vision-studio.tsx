"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Download, ExternalLink, Film, ImagePlus, Loader2, Play, TriangleAlert, X } from "lucide-react";
import { toast } from "sonner";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Textarea } from "@/components/ui/textarea";

type Status = "idle" | "loading" | "done" | "error";

interface QualityPreset {
  name: string;
  label: string;
  description: string;
  steps: number;
  guidance: number;
  upscale: number;
}

interface VisionState {
  ready: boolean;
  modelInstalled: boolean;
  cuda: boolean;
  device?: string;
  defaultModel?: string;
  availableModels?: string[];
  qualities?: Record<string, QualityPreset>;
  remote?: {
    available: boolean;
    space?: string;
    spaceId?: string;
    hardware?: string;
    weights?: string;
    error?: string;
    quota?: string;
  };
  core?: {
    ready: boolean;
    vaeCheckpoint?: boolean;
    diffusionCheckpoint?: boolean;
    training?: {
      vae?: { running: boolean; step: number; loss: number | null };
      diffusion?: { running: boolean; step: number; loss: number | null };
    };
  };
  note?: string;
  error?: string;
}

const FALLBACK_QUALITIES: QualityPreset[] = [
  {
    name: "standard",
    label: "Standard",
    description: "The default. Flicker suppression, a sharpen and a gentle grade.",
    steps: 30,
    guidance: 5,
    upscale: 1,
  },
  {
    name: "cinematic",
    label: "Cinematic",
    description: "More sampling, a full grade and a two-times upscale.",
    steps: 50,
    guidance: 5.5,
    upscale: 2,
  },
];

export function HoneyVisionStudio() {
  const [prompt, setPrompt] = useState("");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [quality, setQuality] = useState("standard");
  const [steps, setSteps] = useState(30);
  const [guidance, setGuidance] = useState(5);
  const [seed, setSeed] = useState(0);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [model, setModel] = useState<VisionState | null>(null);
  const [usedPrompt, setUsedPrompt] = useState<string | null>(null);
  const [usedWhere, setUsedWhere] = useState<string | null>(null);
  const [sourceImage, setSourceImage] = useState<string | null>(null);
  const [token, setToken] = useState("");
  const [backend, setBackend] = useState<"local" | "remote" | "core">("local");
  const fileInput = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/honey-vision/status")
      .then((response) => response.json())
      .then((data: VisionState) => {
        if (cancelled) return;
        setModel(data);
        // A machine with no GPU is not a machine that cannot make video, so
        // the backend that can actually run is chosen for it: the free GPU
        // Space when it has quota left, and HONEY Core, our own model,
        // when the shared quota is spent.
        if (!data.ready) {
          const quotaSpent = data.remote?.quota === "spent";
          if ((data.remote?.available ?? false) && !quotaSpent) {
            setBackend("remote");
          } else if (data.core?.ready ?? false) {
            setBackend("core");
          }
        }
      })
      .catch(() => {
        if (!cancelled) {
          setModel({
            ready: false,
            modelInstalled: false,
            cuda: false,
            error: "Could not reach the HONEY Vision status check.",
          });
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

  const generate = useCallback(async () => {
    if (prompt.trim().length === 0) {
      setError("Write a prompt first.");
      setStatus("error");
      return;
    }

    setError(null);
    setStatus("loading");

    try {
      const endpoint =
        backend === "remote"
          ? "/api/honey-vision/space"
          : backend === "core"
            ? "/api/honey"
            : "/api/honey-vision";
      const response = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: prompt.trim(),
          negativePrompt: negativePrompt.trim(),
          quality,
          steps,
          guidance,
          seed,
          // HONEY Core is conditioned on the prompt alone, so a frame is not
          // sent to it: it has no way to take one.
          image: backend === "core" ? "" : (sourceImage ?? ""),
          token: backend === "remote" ? token : "",
          ...(backend === "core" ? { frames: 24, fps: 12, scale: 4 } : {}),
        }),
      });

      if (!response.ok) {
        const payload = await response.json().catch(() => null);
        throw new Error(payload?.error ?? `The model returned ${response.status}.`);
      }

      const effective = response.headers.get("X-Honey-Prompt");
      if (effective) setUsedPrompt(effective);
      const where = response.headers.get("X-Honey-Where");
      if (where) setUsedWhere(where);
      else if (backend === "core") setUsedWhere("HONEY, our own model, on this machine");

      const blob = await response.blob();
      if (videoUrl) URL.revokeObjectURL(videoUrl);
      setVideoUrl(URL.createObjectURL(blob));
      setStatus("done");
      toast.success("Video ready");
    } catch (err) {
      const message = err instanceof Error ? err.message : "Generation failed.";
      setError(message);
      setStatus("error");
      toast.error(message);
    }
  }, [
    prompt,
    negativePrompt,
    quality,
    steps,
    guidance,
    seed,
    sourceImage,
    videoUrl,
    backend,
    token,
  ]);

  const isLoading = status === "loading";
  const localReady = model !== null && model.ready;
  const remoteReady = model !== null && (model.remote?.available ?? false);
  const coreReady = model !== null && (model.core?.ready ?? false);
  const unavailable = model !== null && !localReady && !remoteReady && !coreReady;
  const canGenerate =
    backend === "remote" ? remoteReady : backend === "core" ? coreReady : localReady;

  return (
    <div className="grid w-full gap-6 lg:grid-cols-[minmax(0,1.55fr)_minmax(320px,1fr)] lg:items-start">
      <Card className="glass-panel animate-rise rounded-2xl border-0 lg:sticky lg:top-24">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <span className="grid size-9 place-items-center rounded-xl bg-primary/10 text-primary">
              <Film className="size-4" aria-hidden />
            </span>
            Preview
          </CardTitle>
          <CardDescription>
            HONEY Vision runs a pretrained open-weight video foundation
            (Wan2.1, Apache-2.0). It runs on the GPU of this machine, on a free
            GPU Space when there is no GPU here, or on HONEY Core, our own
            model, which needs only a CPU.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {sourceImage && !videoUrl && (
            <div className="mb-4 overflow-hidden rounded-xl border border-border/60">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={sourceImage}
                alt="The frame the clip will start from"
                className="max-h-48 w-full object-contain"
              />
            </div>
          )}

          <div className="flex aspect-video w-full items-center justify-center overflow-hidden rounded-xl border border-border/60 bg-gradient-to-br from-muted/70 via-muted/30 to-background">
            {videoUrl ? (
              <video
                src={videoUrl}
                controls
                playsInline
                className="max-h-full w-full object-contain"
              />
            ) : (
              <div className="flex flex-col items-center gap-3 px-6 text-center text-muted-foreground">
                <div
                  className={`grid size-14 place-items-center rounded-2xl border border-border/60 bg-card/70 ${
                    isLoading ? "animate-pulse" : ""
                  }`}
                >
                  {isLoading ? (
                    <Loader2 className="size-6 animate-spin" />
                  ) : (
                    <Film className="size-6" />
                  )}
                </div>
                <p className="text-sm font-medium text-foreground">
                  {isLoading ? "Sampling the foundation model…" : "Your clip appears here"}
                </p>
                <p className="text-xs">
                  {isLoading
                    ? "This takes a few minutes on a free GPU."
                    : "Write a prompt, or upload a frame to animate."}
                </p>
              </div>
            )}
          </div>

          {isLoading && (
            <div className="mt-4 h-1.5 w-full overflow-hidden rounded-full bg-muted">
              <div className="animate-shimmer h-full w-full rounded-full bg-gradient-to-r from-primary/20 via-primary to-primary/20" />
            </div>
          )}

          {status === "error" && error && (
            <Alert variant="destructive" className="mt-4">
              <TriangleAlert className="size-4" />
              <AlertTitle>Generation failed</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}

          {videoUrl && (
            <div className="glass-panel-strong mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl p-3">
              <span className="flex items-center gap-2 text-xs text-muted-foreground">
                <Film className="size-4" aria-hidden />
                honey-vision.mp4
              </span>
              <div className="flex flex-wrap gap-2">
                <Button asChild size="sm">
                  <a href={videoUrl} download="honey-vision.mp4">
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

          {usedPrompt && (
            <div className="surface-soft mt-4 rounded-xl p-3">
              <p className="text-xs font-medium">Prompt used</p>
              <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
                {usedPrompt}
              </p>
              {usedWhere && (
                <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                  Generated on {usedWhere}.
                </p>
              )}
            </div>
          )}
        </CardContent>
      </Card>

      <Card className="glass-panel animate-rise rounded-2xl border-0">
        <CardHeader>
          <CardTitle>Prompt</CardTitle>
          <CardDescription>
            One prompt, one clip. The foundation model reads cinematic
            phrasing: describe the shot, the camera and the subject.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {unavailable && (
            <Alert>
              <TriangleAlert className="size-4" />
              <AlertTitle>No video backend available</AlertTitle>
              <AlertDescription>
                {model?.error ??
                  "HONEY Vision needs either a CUDA GPU with the foundation weights installed, or a free GPU Space that is reachable from here. Neither is available right now."}
              </AlertDescription>
            </Alert>
          )}

          {!unavailable && (
            <div className="space-y-2">
              <Label htmlFor="vision-backend">Run on</Label>
              <Select
                value={backend}
                onValueChange={(value) =>
                  setBackend(value as "local" | "remote" | "core")
                }
                disabled={isLoading}
              >
                <SelectTrigger id="vision-backend">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="local" disabled={!localReady}>
                    This machine {localReady ? "" : "(no GPU here)"}
                  </SelectItem>
                  <SelectItem value="remote" disabled={!remoteReady}>
                    A free GPU{" "}
                    {remoteReady
                      ? ""
                      : model?.remote?.quota === "spent"
                        ? "(quota spent)"
                        : "(unreachable)"}
                  </SelectItem>
                  <SelectItem value="core" disabled={!coreReady}>
                    HONEY Core {coreReady ? "" : "(still training)"}
                  </SelectItem>
                </SelectContent>
              </Select>
              <p className="text-xs text-muted-foreground">
                {backend === "remote"
                  ? model?.remote?.quota === "spent"
                    ? "The shared free GPU quota for this machine is spent. A Hugging Face token raises it, and the clip is still generated on the Space — upstream open weights, unmodified."
                    : `The clip is generated on ${model?.remote?.space ?? "a free GPU Space"} and comes back to the browser. The weights are the upstream open ones, unmodified.`
                  : backend === "core"
                    ? "HONEY, our own model, runs on the CPU of this machine. Every frame is synthesised from scratch."
                    : "The foundation model runs locally on the GPU of this machine."}
              </p>
            </div>
          )}

          <div className="space-y-2">
            <Label htmlFor="vision-prompt">Prompt</Label>
            <Textarea
              id="vision-prompt"
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              placeholder="A basketball player drives to the hoop and dunks, wide shot, handheld camera"
              rows={5}
              className="resize-none text-base"
            />
          </div>

          <div className="space-y-2">
            <Label htmlFor="vision-image">Start from an image</Label>
            {sourceImage ? (
              <div className="relative overflow-hidden rounded-lg border">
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
              id="vision-image"
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(event) => pickImage(event.target.files?.[0])}
            />
            <p className="text-xs text-muted-foreground">
              Optional. With an image the clip starts from that frame and
              animates it, which is the strongest way to keep a subject
              looking like the subject.
            </p>
          </div>

          <div className="space-y-2">
            <Label htmlFor="vision-quality">Quality</Label>
            <Select
              value={quality}
              onValueChange={(value) => {
                setQuality(value);
                const preset = model?.qualities?.[value];
                if (preset) {
                  setSteps(preset.steps);
                  setGuidance(preset.guidance);
                }
              }}
              disabled={isLoading}
            >
              <SelectTrigger id="vision-quality">
                <SelectValue placeholder="Standard" />
              </SelectTrigger>
              <SelectContent>
                {(model?.qualities
                  ? Object.values(model.qualities)
                  : FALLBACK_QUALITIES
                ).map((preset) => (
                  <SelectItem key={preset.name} value={preset.name}>
                    {preset.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <p className="text-xs text-muted-foreground">
              {model?.qualities?.[quality]?.description ??
                "Higher quality samples longer and refines the frames."}
            </p>
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <Label htmlFor="vision-steps">Sampling steps</Label>
              <span className="text-sm tabular-nums text-muted-foreground">
                {steps}
              </span>
            </div>
            <Slider
              id="vision-steps"
              min={10}
              max={60}
              step={5}
              value={[steps]}
              onValueChange={([value]) => setSteps(value)}
              disabled={isLoading}
            />
          </div>

          {backend === "remote" && (
            <div className="space-y-2">
              <Label htmlFor="vision-token">Hugging Face token</Label>
              <Input
                id="vision-token"
                type="password"
                autoComplete="off"
                value={token}
                onChange={(event) => setToken(event.target.value)}
                placeholder="hf_…"
                disabled={isLoading}
              />
              <p className="text-xs text-muted-foreground">
                Optional. The free GPU quota is shared per IP and is often
                used up; a token raises it. The token is used for this run
                only and is never written to disk.
              </p>
            </div>
          )}

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <Label htmlFor="vision-guidance">Prompt adherence</Label>
              <span className="text-sm tabular-nums text-muted-foreground">
                {guidance.toFixed(1)}
              </span>
            </div>
            <Slider
              id="vision-guidance"
              min={1}
              max={10}
              step={0.5}
              value={[guidance]}
              onValueChange={([value]) => setGuidance(value)}
              disabled={isLoading}
            />
          </div>

          <div className="space-y-2">
            <Label htmlFor="vision-negative">Avoid</Label>
            <Textarea
              id="vision-negative"
              value={negativePrompt}
              onChange={(event) => setNegativePrompt(event.target.value)}
              placeholder="crowded background, text on screen"
              rows={2}
              className="resize-none text-base"
              disabled={isLoading}
            />
            <p className="text-xs text-muted-foreground">
              Added to the defaults that keep blur, artefacts and watermarks
              out of the clip.
            </p>
          </div>

          <div className="space-y-2">
            <Label htmlFor="vision-seed">Seed</Label>
            <Input
              id="vision-seed"
              type="number"
              inputMode="numeric"
              value={seed}
              onChange={(event) => setSeed(Number(event.target.value) || 0)}
              disabled={isLoading}
            />
          </div>

          <Button
            size="lg"
            className="w-full shadow-sm"
            onClick={generate}
            disabled={isLoading || !canGenerate}
          >
            {isLoading ? (
              <>
                <Loader2 className="size-4 animate-spin" />
                Generating…
              </>
            ) : (
              <>
                <Play className="size-4" />
                {sourceImage ? "Animate the image" : "Generate video"}
              </>
            )}
          </Button>

          {model?.defaultModel && (
            <p className="text-xs text-muted-foreground">
              Foundation: {model.defaultModel}. Weights by Alibaba, Apache-2.0.
            </p>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
