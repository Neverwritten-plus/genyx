"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Download, Film, Loader2, Play, Square, TriangleAlert } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { buildScenes, renderVideo, type VideoOptions, type VideoStyle } from "@/lib/video";
import { MOODS, type Mood } from "@/lib/audio";

type Status = "idle" | "recording" | "done" | "error";

const STYLES: { value: VideoStyle; label: string; hint: string }[] = [
  { value: "aurora", label: "Aurora", hint: "Soft drifting colour fields" },
  { value: "pulse", label: "Pulse", hint: "Warm rhythmic wash" },
  { value: "grid", label: "Grid", hint: "Technical moving grid" },
];

export function VideoStudio() {
  const [prompt, setPrompt] = useState("");
  const [aspect, setAspect] = useState<VideoOptions["aspect"]>("16:9");
  const [secondsPerScene, setSecondsPerScene] = useState(3);
  const [style, setStyle] = useState<VideoStyle>("aurora");
  const [mood, setMood] = useState<Mood | null>("lofi");
  const [showPrompt, setShowPrompt] = useState(false);
  const [status, setStatus] = useState<Status>("idle");
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const handleRef = useRef<{ cancel: () => void } | null>(null);
  const cancelledRef = useRef(false);

  useEffect(() => {
    return () => {
      handleRef.current?.cancel();
    };
  }, []);

  const generate = useCallback(async () => {
    if (prompt.trim().length === 0) {
      setError("Write a script or prompt first.");
      setStatus("error");
      return;
    }

    setError(null);
    setStatus("recording");
    setProgress(0);
    cancelledRef.current = false;
    if (videoUrl) {
      URL.revokeObjectURL(videoUrl);
      setVideoUrl(null);
    }

    const scenes = buildScenes(prompt);
    try {
      const handle = renderVideo(
        scenes,
        { aspect, secondsPerScene, style, showPrompt, mood },
        setProgress,
      );
      handleRef.current = handle;
      const blob = await handle.promise;
      if (cancelledRef.current) return;
      const url = URL.createObjectURL(blob);
      setVideoUrl(url);
      setProgress(1);
      setStatus("done");
      toast.success("Video ready");
    } catch (err) {
      if (cancelledRef.current) return;
      const message =
        err instanceof Error ? err.message : "Something went wrong while recording.";
      setError(message);
      setStatus("error");
      toast.error(message);
    } finally {
      handleRef.current = null;
    }
  }, [prompt, aspect, secondsPerScene, style, showPrompt, mood, videoUrl]);

  const cancel = () => {
    cancelledRef.current = true;
    handleRef.current?.cancel();
    handleRef.current = null;
    setStatus("idle");
    setProgress(0);
    toast("Recording cancelled");
  };

  const isRecording = status === "recording";

  return (
    <div className="grid w-full gap-6 lg:grid-cols-[minmax(0,1.55fr)_minmax(320px,1fr)] lg:items-start">
      <Card className="animate-rise rounded-3xl border-0 bg-transparent shadow-none lg:sticky lg:top-8">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Film className="size-4" />
            Preview
          </CardTitle>
          <CardDescription>
            Your video renders in real time, so it plays once while recording.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="flex aspect-video w-full items-center justify-center overflow-hidden rounded-3xl border border-border bg-neutral-950 shadow-sm">
            {videoUrl ? (
              <video
                src={videoUrl}
                controls
                playsInline
                className="max-h-full w-full object-contain"
              />
            ) : (
              <div className="flex flex-col items-center gap-3 text-center text-white/60">
                <span className="grid size-16 place-items-center rounded-full border border-white/10 bg-white/5">
                  <Film className="size-7" />
                </span>
                <p className="text-sm text-white/80">
                  {isRecording
                    ? "Recording…"
                    : "Your generated video will appear here."}
                </p>
              </div>
            )}
          </div>

          {isRecording && (
            <div className="mt-4 space-y-2">
              <Progress value={Math.round(progress * 100)} />
              <p className="text-xs text-muted-foreground">
                Rendering {Math.round(progress * 100)}% — keep this tab visible.
              </p>
            </div>
          )}

          {status === "error" && error && (
            <div className="mt-4 flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
              <TriangleAlert className="mt-0.5 size-4 shrink-0" />
              <p>{error}</p>
            </div>
          )}

          {videoUrl && (
            <div className="surface-raised mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl p-3">
              <span className="flex items-center gap-2 text-xs text-muted-foreground">
                <Film className="size-4" aria-hidden />
                video-studio.webm
              </span>
              <div className="flex flex-wrap gap-2">
                <Button asChild size="sm">
                  <a href={videoUrl} download="video-studio.webm">
                    <Download className="size-4" />
                    Download
                  </a>
                </Button>
                <Button variant="outline" size="sm" asChild>
                  <a href={videoUrl} target="_blank" rel="noreferrer">
                    Open
                  </a>
                </Button>
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      <Card className="surface-card animate-rise rounded-3xl border-0">
        <CardHeader>
          <CardTitle>Generate</CardTitle>
          <CardDescription>
            Each line or sentence becomes a scene.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="space-y-2">
            <Label htmlFor="prompt">Script or prompt</Label>
            <Textarea
              id="prompt"
              value={prompt}
              onChange={(e) => {
                setPrompt(e.target.value);
                if (status === "error") {
                  setStatus("idle");
                  setError(null);
                }
              }}
              placeholder={"Launch day\nOur product finally ships\nJoin the waitlist"}
              rows={6}
              className="resize-none text-base"
            />
          </div>

          <div className="space-y-2">
            <Label htmlFor="aspect">Aspect ratio</Label>
            <Select
              value={aspect}
              onValueChange={(v) => setAspect(v as VideoOptions["aspect"])}
            >
              <SelectTrigger id="aspect">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="16:9">Landscape · 16:9</SelectItem>
                <SelectItem value="9:16">Vertical · 9:16</SelectItem>
                <SelectItem value="1:1">Square · 1:1</SelectItem>
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-2">
            <Label htmlFor="style">Visual style</Label>
            <Select value={style} onValueChange={(v) => setStyle(v as VideoStyle)}>
              <SelectTrigger id="style">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {STYLES.map((s) => (
                  <SelectItem key={s.value} value={s.value}>
                    {s.label} — {s.hint}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-2">
            <Label htmlFor="sound">Soundtrack</Label>
            <Select
              value={mood ?? "none"}
              onValueChange={(v) => setMood(v === "none" ? null : (v as Mood))}
            >
              <SelectTrigger id="sound">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="none">No sound</SelectItem>
                {MOODS.map((m) => (
                  <SelectItem key={m.value} value={m.value}>
                    {m.label} — {m.hint}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <Label htmlFor="duration">Seconds per scene</Label>
              <span className="text-sm tabular-nums text-muted-foreground">
                {secondsPerScene}s
              </span>
            </div>
            <Slider
              id="duration"
              min={1}
              max={6}
              step={1}
              value={[secondsPerScene]}
              onValueChange={([v]) => setSecondsPerScene(v)}
            />
          </div>

          <div className="flex items-center justify-between gap-4">
            <Label htmlFor="caption" className="text-sm font-normal text-muted-foreground">
              Show watermark
            </Label>
            <Switch
              id="caption"
              checked={showPrompt}
              onCheckedChange={setShowPrompt}
            />
          </div>

          {isRecording ? (
            <Button variant="outline" className="w-full" onClick={cancel}>
              <Square className="size-4" />
              Stop
            </Button>
          ) : (
            <Button className="w-full" onClick={generate}>
              <Play className="size-4" />
              Generate video
            </Button>
          )}

          {isRecording && (
            <p className="flex items-center justify-center gap-2 text-sm text-muted-foreground">
              <Loader2 className="size-4 animate-spin" />
              Recording in progress…
            </p>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
