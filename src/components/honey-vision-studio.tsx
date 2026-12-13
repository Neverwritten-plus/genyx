"use client";

import { useCallback, useEffect, useState } from "react";
import { Download, Film, Loader2, Play, TriangleAlert } from "lucide-react";
import { toast } from "sonner";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Textarea } from "@/components/ui/textarea";

type Status = "idle" | "loading" | "done" | "error";

interface VisionState {
  ready: boolean;
  modelInstalled: boolean;
  cuda: boolean;
  device?: string;
  defaultModel?: string;
  availableModels?: string[];
  note?: string;
  error?: string;
}

export function HoneyVisionStudio() {
  const [prompt, setPrompt] = useState("");
  const [steps, setSteps] = useState(30);
  const [guidance, setGuidance] = useState(5);
  const [seed, setSeed] = useState(0);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [model, setModel] = useState<VisionState | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/honey-vision/status")
      .then((response) => response.json())
      .then((data: VisionState) => {
        if (!cancelled) setModel(data);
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

  const generate = useCallback(async () => {
    if (prompt.trim().length === 0) {
      setError("Write a prompt first.");
      setStatus("error");
      return;
    }

    setError(null);
    setStatus("loading");

    try {
      const response = await fetch("/api/honey-vision", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: prompt.trim(),
          steps,
          guidance,
          seed,
        }),
      });

      if (!response.ok) {
        const payload = await response.json().catch(() => null);
        throw new Error(payload?.error ?? `The model returned ${response.status}.`);
      }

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
  }, [prompt, steps, guidance, seed, videoUrl]);

  const isLoading = status === "loading";
  const unavailable = model !== null && !model.ready;

  return (
    <div className="grid w-full max-w-5xl gap-8 lg:grid-cols-[minmax(0,1fr)_360px]">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Film className="size-4" />
            Preview
          </CardTitle>
          <CardDescription>
            HONEY Vision runs a pretrained open-weight video foundation
            (Wan2.1, Apache-2.0) with a LoRA adapter on top. It needs a CUDA
            GPU, so a clip takes minutes rather than seconds.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="flex aspect-video w-full items-center justify-center overflow-hidden rounded-lg border bg-muted/40">
            {videoUrl ? (
              <video
                src={videoUrl}
                controls
                playsInline
                className="max-h-full w-full object-contain"
              />
            ) : (
              <div className="flex flex-col items-center gap-2 text-center text-muted-foreground">
                <Film className="size-8" />
                <p className="text-sm">
                  {isLoading
                    ? "Sampling the foundation model…"
                    : "Your video will appear here."}
                </p>
              </div>
            )}
          </div>

          {isLoading && (
            <div className="mt-4 flex items-center justify-center gap-2 text-sm text-muted-foreground">
              <Loader2 className="size-4 animate-spin" />
              Generating with the diffusion foundation. This takes a few
              minutes on a free GPU.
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
            <div className="mt-4 flex flex-wrap gap-2">
              <Button asChild>
                <a href={videoUrl} download="honey-vision.mp4">
                  <Download className="size-4" />
                  Download MP4
                </a>
              </Button>
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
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
              <AlertTitle>Not installed here</AlertTitle>
              <AlertDescription>
                {model?.error ??
                  (model?.cuda
                    ? "The foundation weights are not installed on this machine. Set HONEY_VISION_MODEL_DIR to a local snapshot of Wan2.1-T2V-1.3B-Diffusers."
                    : "HONEY Vision needs a CUDA GPU. Run the Colab or Kaggle notebook to generate clips on a free GPU, or use the HONEY model tab for CPU generation.")}
              </AlertDescription>
            </Alert>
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
            className="w-full"
            onClick={generate}
            disabled={isLoading || unavailable}
          >
            {isLoading ? (
              <>
                <Loader2 className="size-4 animate-spin" />
                Generating…
              </>
            ) : (
              <>
                <Play className="size-4" />
                Generate video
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
