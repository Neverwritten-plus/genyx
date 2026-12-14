"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Download, ExternalLink, Film, ImagePlus, Loader2, PlugZap, Play, TriangleAlert, X } from "lucide-react";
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
  colab?: {
    available: boolean;
    reachable: boolean;
    url?: string;
    hardware?: string;
    weights?: string;
    device?: string;
    error?: string;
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
  const [colabUrl, setColabUrl] = useState("");
  const [colabProbe, setColabProbe] = useState<{ ok: boolean; message: string } | null>(
    null,
  );
  const [colabStage, setColabStage] = useState<string | null>(null);
  const [backend, setBackend] = useState<"local" | "remote" | "colab" | "core">("local");
  const fileInput = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/honey-vision/status")
      .then((response) => response.json())
      .then((data: VisionState) => {
        if (cancelled) return;
        setModel(data);
        // A machine with no GPU is not a machine that cannot make video, so
        // the backend that can actually run is chosen for it: a connected
        // Colab GPU first, then the free GPU Space when it has quota left,
        // then HONEY Core, our own model, when the shared quota is spent.
        if (!data.ready) {
          const quotaSpent = data.remote?.quota === "spent";
          if (data.colab?.available ?? false) {
            setBackend("colab");
            if (data.colab?.url) setColabUrl(data.colab.url);
          } else if ((data.remote?.available ?? false) && !quotaSpent) {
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

  const probeColab = useCallback(async () => {
    const url = colabUrl.trim();
    if (!url) {
      setColabProbe({ ok: false, message: "Paste the tunnel URL first." });
      return;
    }
    setColabProbe({ ok: true, message: "Checking the worker…" });
    try {
      const response = await fetch(
        `/api/honey-vision/colab?url=${encodeURIComponent(url)}`,
      );
      const data = (await response.json()) as {
        reachable?: boolean;
        device?: string;
        features?: string[];
        error?: string;
      };
      if (data.reachable && data.features && !data.features.includes("jobs")) {
        setColabProbe({
          ok: false,
          message:
            "This worker is an older build without the job API. Restart the runtime (Colab: Runtime → Restart session; Kaggle: Run → Restart & clear cell outputs), Run all, then reconnect.",
        });
      } else if (data.reachable) {
        setColabProbe({
          ok: true,
          message: `Connected — worker is serving ${data.device || "CUDA"}.`,
        });
      } else {
        setColabProbe({
          ok: false,
          message: data.error || "The worker did not answer.",
        });
      }
    } catch (err) {
      setColabProbe({
        ok: false,
        message: err instanceof Error ? err.message : "Probe failed.",
      });
    }
  }, [colabUrl]);

  const runColabJob = useCallback(async (): Promise<Blob> => {
    const url = colabUrl.trim();
    const submit = await fetch("/api/honey-vision/colab", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: prompt.trim(),
        negativePrompt: negativePrompt.trim(),
        quality,
        steps,
        guidance,
        seed,
        image: sourceImage ?? "",
        url,
      }),
    });
    const started = (await submit.json().catch(() => null)) as
      | { jobId?: string; error?: string }
      | null;
    if (!submit.ok || !started?.jobId) {
      throw new Error(started?.error ?? `The worker returned ${submit.status}.`);
    }
    const jobId = started.jobId;

    // Poll. Each request is short, so nothing in the chain hits a proxy
    // timeout; a clip that takes ten minutes is fine this way and fatal as
    // one blocking call.
    const deadline = Date.now() + 30 * 60 * 1000;
    const began = Date.now();
    let completed = false;
    let misses = 0;
    while (Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 5000));
      const seconds = Math.round((Date.now() - began) / 1000);
      let statusResponse: Response;
      try {
        statusResponse = await fetch(
          `/api/honey-vision/colab?url=${encodeURIComponent(url)}&job=${encodeURIComponent(jobId)}`,
        );
      } catch {
        misses += 1;
        if (misses >= 12) {
          throw new Error("Lost contact with the Colab worker. The session or tunnel may have dropped.");
        }
        setColabStage(`Reconnecting to the Colab worker… ${seconds}s`);
        continue;
      }
      const statusData = (await statusResponse.json().catch(() => null)) as
        | { status?: string; error?: string }
        | null;
      if (!statusResponse.ok) {
        // A quick tunnel can answer 502/504 while it reconnects; only give up
        // after a sustained outage rather than failing on one blip.
        misses += 1;
        if (misses >= 12) {
          throw new Error(
            statusData?.error ??
              `Lost contact with the Colab worker (HTTP ${statusResponse.status}).`,
          );
        }
        setColabStage(`Reconnecting to the Colab worker… ${seconds}s`);
        continue;
      }
      misses = 0;
      if (statusData?.status === "completed") {
        completed = true;
        break;
      }
      if (statusData?.status === "failed") {
        throw new Error(statusData?.error || "The job failed on the worker.");
      }
      setColabStage(`Generating on the Colab GPU… ${seconds}s`);
    }
    if (!completed) {
      throw new Error("The Colab job did not finish within 30 minutes.");
    }

    const clipResponse = await fetch(
      `/api/honey-vision/colab?url=${encodeURIComponent(url)}&job=${encodeURIComponent(jobId)}&clip=1`,
    );
    if (!clipResponse.ok) {
      const detail = (await clipResponse.json().catch(() => null)) as
        | { error?: string }
        | null;
      throw new Error(detail?.error ?? "The clip was not ready.");
    }
    const effective = clipResponse.headers.get("X-Honey-Prompt");
    if (effective) setUsedPrompt(effective);
    const where = clipResponse.headers.get("X-Honey-Where");
    if (where) setUsedWhere(where);
    return await clipResponse.blob();
  }, [
    colabUrl,
    guidance,
    negativePrompt,
    prompt,
    quality,
    seed,
    sourceImage,
    steps,
  ]);

  const generate = useCallback(async () => {
    if (prompt.trim().length === 0) {
      setError("Write a prompt first.");
      setStatus("error");
      return;
    }

    setError(null);
    setStatus("loading");

    try {
      if (backend === "colab") {
        const blob = await runColabJob();
        if (videoUrl) URL.revokeObjectURL(videoUrl);
        setVideoUrl(URL.createObjectURL(blob));
        setStatus("done");
        toast.success("Video ready");
        return;
      }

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
          // Both HONEY Core and the free-GPU path accept a start frame; the
          // local model animates it from its own VAE latent.
          image: sourceImage ?? "",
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
    } finally {
      setColabStage(null);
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
    runColabJob,
  ]);

  const isLoading = status === "loading";
  const localReady = model !== null && model.ready;
  const remoteReady = model !== null && (model.remote?.available ?? false);
  const colabReady = model !== null && (model.colab?.available ?? false);
  const coreReady = model !== null && (model.core?.ready ?? false);
  // Colab is always offered: it needs nothing from this machine, only a URL
  // the user pastes from their own notebook.
  const unavailable =
    model !== null && !localReady && !remoteReady && !colabReady && !coreReady;
  const canGenerate =
    backend === "colab"
      ? colabReady || colabUrl.trim().length > 0
      : backend === "remote"
        ? remoteReady
        : backend === "core"
          ? coreReady
          : localReady;

  return (
    <div className="grid w-full gap-6 lg:grid-cols-[minmax(0,1.55fr)_minmax(320px,1fr)] lg:items-start">
      <Card className="animate-rise rounded-3xl border-0 bg-transparent shadow-none lg:sticky lg:top-8">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <span className="grid size-9 place-items-center rounded-xl bg-primary/10 text-primary">
              <Film className="size-4" aria-hidden />
            </span>
            Preview
          </CardTitle>
          <CardDescription>
            An open-weight foundation (Wan2.1, Apache-2.0) on a free GPU, or
            HONEY Core on this CPU when there is no GPU.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {sourceImage && !videoUrl && (
            <div className="mb-4 overflow-hidden rounded-xl border border-border">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={sourceImage}
                alt="The frame the clip will start from"
                className="max-h-48 w-full object-contain"
              />
            </div>
          )}

          <div className="flex aspect-video w-full items-center justify-center overflow-hidden rounded-3xl border border-border bg-neutral-950 shadow-sm">
            {videoUrl ? (
              <video
                src={videoUrl}
                controls
                playsInline
                className="max-h-full w-full object-contain"
              />
            ) : (
              <div className="flex flex-col items-center gap-4 px-6 text-center">
                <div
                  className={`grid size-16 place-items-center rounded-full border border-white/10 bg-white/5 text-white/50 ${
                    isLoading ? "animate-pulse" : ""
                  }`}
                >
                  {isLoading ? (
                    <Loader2 className="size-7 animate-spin" />
                  ) : (
                    <Film className="size-7" />
                  )}
                </div>
                <div className="space-y-1">
                  <p className="text-sm font-medium text-white/90">
                    {isLoading
                      ? colabStage || "Sampling the foundation model…"
                      : "Your clip appears here"}
                  </p>
                  <p className="max-w-xs text-xs leading-relaxed text-white/50">
                    {isLoading
                      ? "This takes a few minutes on a free GPU."
                      : "Write a prompt, or upload a frame to animate."}
                  </p>
                </div>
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
            <div className="surface-raised mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl p-3">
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

      <Card className="surface-card animate-rise rounded-3xl border-0">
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
              <AlertTitle>No local backend on this machine</AlertTitle>
              <AlertDescription>
                This machine has no CUDA GPU and the free Space is not usable
                right now. Run the Colab or Kaggle worker notebook and paste
                its URL below to generate on a free GPU.
              </AlertDescription>
            </Alert>
          )}

          <div className="space-y-2">
            <Label htmlFor="vision-backend">Run on</Label>
              <Select
                value={backend}
                onValueChange={(value) =>
                  setBackend(value as "local" | "remote" | "colab" | "core")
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
                  <SelectItem value="colab">
                    Colab GPU{" "}
                    {colabReady ? "(connected)" : colabUrl.trim() ? "(URL set)" : "(paste a URL)"}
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
                {backend === "colab"
                  ? "Your Colab or Kaggle GPU runs honey_vision/notebooks/honey_vision_colab_worker.ipynb (or honey_vision_kaggle_worker.ipynb) and exposes it through a free tunnel. The clip is generated on that GPU with the upstream open weights, unmodified."
                  : backend === "remote"
                    ? model?.remote?.quota === "spent"
                      ? "The shared free GPU quota for this machine is spent. A Hugging Face token raises it, and the clip is still generated on the Space — upstream open weights, unmodified."
                      : `The clip is generated on ${model?.remote?.space ?? "a free GPU Space"} and comes back to the browser. The weights are the upstream open ones, unmodified.`
                    : backend === "core"
                      ? "HONEY, our own model, runs on the CPU of this machine. Every frame is synthesised from scratch."
                      : "The foundation model runs locally on the GPU of this machine."}
              </p>

              {backend === "colab" && (
                <div className="space-y-1.5 pt-1">
                  <Label htmlFor="vision-colab-url" className="text-xs">
                    Colab worker URL
                  </Label>
                  <Input
                    id="vision-colab-url"
                    type="url"
                    inputMode="url"
                    placeholder="https://random-words.trycloudflare.com"
                    value={colabUrl}
                    onChange={(event) => setColabUrl(event.target.value)}
                    disabled={isLoading}
                    className="text-sm"
                  />
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    className="w-full"
                    onClick={probeColab}
                    disabled={isLoading || colabUrl.trim().length === 0}
                  >
                    <PlugZap className="size-3.5" />
                    Test connection
                  </Button>
                  <p className="text-[11px] leading-relaxed text-muted-foreground">
                    Run the notebook, then paste the <code>trycloudflare.com</code>{" "}
                    URL it prints. It stays in this tab only.
                  </p>
                  {colabProbe && (
                    <p
                      className={`text-[11px] leading-relaxed ${
                        colabProbe.ok ? "text-emerald-600" : "text-destructive"
                      }`}
                    >
                      {colabProbe.message}
                    </p>
                  )}
                </div>
              )}
          </div>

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
