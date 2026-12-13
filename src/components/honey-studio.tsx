"use client";

import { useCallback, useEffect, useState } from "react";
import { Cpu, Download, Loader2, Play, TriangleAlert } from "lucide-react";
import { toast } from "sonner";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Textarea } from "@/components/ui/textarea";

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

export function HoneyStudio() {
  const [prompt, setPrompt] = useState("");
  const [steps, setSteps] = useState(50);
  const [guidance, setGuidance] = useState(3);
  const [seed, setSeed] = useState(0);
  const [duration, setDuration] = useState(3);
  const [segments, setSegments] = useState(1);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [model, setModel] = useState<HoneyState | null>(null);
  const [gate, setGate] = useState<{ passed: boolean; checks: number } | null>(
    null,
  );
  const [dialogue, setDialogue] = useState("");
  const [speech, setSpeech] = useState<{ seconds: number; note: string } | null>(
    null,
  );

  useEffect(() => {
    let cancelled = false;
    fetch("/api/honey/status")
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

    const fps = 12;
    const frames = Math.min(Math.max(Math.round(duration * fps), 8), 64);

    try {
      const response = await fetch("/api/honey", {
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
  }, [prompt, steps, guidance, seed, duration, videoUrl, dialogue, segments]);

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
    <div className="grid w-full max-w-5xl gap-8 lg:grid-cols-[minmax(0,1fr)_360px]">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Cpu className="size-4" />
            Preview
          </CardTitle>
          <CardDescription>
            HONEY generates every frame from your prompt, so it takes a moment on
            CPU.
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
                <Cpu className="size-8" />
                <p className="text-sm">
                  {isLoading ? "Generating frames…" : "Your video will appear here."}
                </p>
              </div>
            )}
          </div>

          {isLoading && (
            <div className="mt-4 flex items-center justify-center gap-2 text-sm text-muted-foreground">
              <Loader2 className="size-4 animate-spin" />
              Sampling the diffusion process…
            </div>
          )}

          {gate && (
            <p className="mt-3 text-xs text-muted-foreground">
              {gate.passed
                ? `Quality gate passed — ${gate.checks} checks on the decoded clip.`
                : `Quality gate flagged ${gate.checks} checks on the decoded clip.`}
            </p>
          )}

          {speech && (
            <p className="mt-2 text-xs text-muted-foreground">
              Dialogue spoken: {speech.seconds.toFixed(2)}s. {speech.note}.
            </p>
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
                <a href={videoUrl} download="honey-video.mp4">
                  <Download className="size-4" />
                  Download MP4
                </a>
              </Button>
              <Button variant="outline" asChild>
                <a href={videoUrl} target="_blank" rel="noreferrer">
                  Open in new tab
                </a>
              </Button>
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Generate</CardTitle>
          <CardDescription>One prompt, one clip, every frame synthesised.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          {modelMissing && (
            <Alert>
              <TriangleAlert className="size-4" />
              <AlertTitle>
                {trainingRunning ? "Still training" : "Weights not found"}
              </AlertTitle>
              <AlertDescription>
                {trainingRunning ? (
                  <>
                    HONEY is being trained on this machine right now
                    {trainingLine ? ` — ${trainingLine}.` : "."} The clip can be
                    sampled as soon as the stages finish.
                  </>
                ) : (
                  <>
                    {model.vaeCheckpoint
                      ? "The diffusion checkpoint is missing."
                      : "The autoencoder checkpoint is missing."}{" "}
                    Train the stages with the scripts in{" "}
                    <code className="font-mono text-xs">honey/</code>, then reload
                    this page.
                  </>
                )}
              </AlertDescription>
            </Alert>
          )}

          <div className="space-y-2">
            <Label htmlFor="honey-prompt">Prompt</Label>
            <Textarea
              id="honey-prompt"
              value={prompt}
              onChange={(event) => {
                setPrompt(event.target.value);
                if (status === "error") {
                  setStatus("idle");
                  setError(null);
                }
              }}
              placeholder="A basketball player dunking at the hoop"
              rows={5}
              className="resize-none text-base"
            />
          </div>

          <div className="space-y-2">
            <Label htmlFor="honey-dialogue">Dialogue (optional)</Label>
            <Textarea
              id="honey-dialogue"
              value={dialogue}
              onChange={(event) => setDialogue(event.target.value)}
              placeholder="You should have left when you had the chance."
              rows={2}
              className="resize-none text-base"
            />
            <p className="text-xs text-muted-foreground">
              The line is spoken over the clip and the mouth is driven by the
              speech — an approximation of lip-sync, not phoneme alignment.
            </p>
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <Label htmlFor="honey-steps">Sampling steps</Label>
              <span className="text-sm tabular-nums text-muted-foreground">{steps}</span>
            </div>
            <Slider
              id="honey-steps"
              min={10}
              max={150}
              step={5}
              value={[steps]}
              onValueChange={([value]) => setSteps(value)}
              disabled={isLoading}
            />
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <Label htmlFor="honey-guidance">Prompt adherence</Label>
              <span className="text-sm tabular-nums text-muted-foreground">
                {guidance.toFixed(1)}
              </span>
            </div>
            <Slider
              id="honey-guidance"
              min={1}
              max={8}
              step={0.5}
              value={[guidance]}
              onValueChange={([value]) => setGuidance(value)}
              disabled={isLoading}
            />
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <Label htmlFor="honey-duration">Duration</Label>
              <span className="text-sm tabular-nums text-muted-foreground">
                {duration}s
              </span>
            </div>
            <Slider
              id="honey-duration"
              min={1}
              max={5}
              step={1}
              value={[duration]}
              onValueChange={([value]) => setDuration(value)}
              disabled={isLoading}
            />
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <Label htmlFor="honey-segments">Segments</Label>
              <span className="text-sm tabular-nums text-muted-foreground">
                {segments}
              </span>
            </div>
            <Slider
              id="honey-segments"
              min={1}
              max={6}
              step={1}
              value={[segments]}
              onValueChange={([value]) => setSegments(value)}
              disabled={isLoading}
            />
            <p className="text-xs text-muted-foreground">
              More than one segment samples the shot in parts and dissolves
              them together; the join between them is measured and reported.
            </p>
          </div>

          <div className="space-y-2">
            <Label htmlFor="honey-seed">Seed</Label>
            <Input
              id="honey-seed"
              type="number"
              inputMode="numeric"
              value={seed}
              onChange={(event) => setSeed(Number(event.target.value) || 0)}
              disabled={isLoading}
            />
          </div>

          <Button className="w-full" onClick={generate} disabled={isLoading}>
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
        </CardContent>
      </Card>
    </div>
  );
}
