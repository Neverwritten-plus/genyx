import fixWebmDuration from "fix-webm-duration";

import { createMusic, type Mood, type MusicTrack } from "@/lib/audio";

export type Scene = {
  text: string;
  hue: number;
  hue2: number;
};

export type VideoStyle = "aurora" | "pulse" | "grid";

export const ASPECT_SIZES = {
  "16:9": { width: 1280, height: 720 },
  "9:16": { width: 720, height: 1280 },
  "1:1": { width: 1080, height: 1080 },
} as const;

function hash(input: string) {
  let h = 2166136261;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function buildScenes(prompt: string): Scene[] {
  const lines = prompt
    .split(/\n+|(?<=[.!?])\s+/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  const source = lines.length > 0 ? lines : ["Your story starts here"];
  const base = hash(prompt);
  return source.slice(0, 8).map((text, i) => {
    const seed = hash(text + i);
    return {
      text,
      hue: (base + (seed % 70)) % 360,
      hue2: (base + 120 + (seed % 90)) % 360,
    };
  });
}

function easeOutCubic(t: number) {
  return 1 - Math.pow(1 - t, 3);
}

function wrapText(ctx: CanvasRenderingContext2D, text: string, maxWidth: number) {
  const words = text.split(/\s+/);
  const lines: string[] = [];
  let current = "";
  for (const word of words) {
    const candidate = current ? `${current} ${word}` : word;
    if (ctx.measureText(candidate).width > maxWidth && current) {
      lines.push(current);
      current = word;
    } else {
      current = candidate;
    }
  }
  if (current) lines.push(current);
  return lines;
}

export type RenderHandle = {
  promise: Promise<Blob>;
  cancel: () => void;
};

export type VideoOptions = {
  aspect: "16:9" | "9:16" | "1:1";
  secondsPerScene: number;
  style: VideoStyle;
  showPrompt: boolean;
  mood: Mood | null;
};

export function renderVideo(
  scenes: Scene[],
  options: VideoOptions,
  onProgress: (ratio: number) => void,
): RenderHandle {
  const { width, height } = ASPECT_SIZES[options.aspect];
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D is not available in this browser.");

  let cancelled = false;
  let raf = 0;
  let recorder: MediaRecorder | null = null;
  let stream: MediaStream | null = null;
  let music: MusicTrack | null = null;
  let recordStart = 0;

  const promise = (async () => {
    const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
      ? "video/webm;codecs=vp9"
      : MediaRecorder.isTypeSupported("video/webm")
        ? "video/webm"
        : "";

    const sceneDuration = options.secondsPerScene * 1000;
    const total = sceneDuration * scenes.length;

    if (options.mood) {
      const track = await createMusic({
        mood: options.mood,
        durationSec: total / 1000,
        scenes: scenes.length,
        sceneDurationSec: options.secondsPerScene,
      });
      music = track;
      if (cancelled) {
        track.stop();
        throw new Error("Recording cancelled.");
      }
      const waitMs = track.startWallMs - performance.now();
      if (waitMs > 0) {
        await new Promise((resolve) => setTimeout(resolve, waitMs));
      }
    }

    const canvasStream = canvas.captureStream(30);
    const tracks = [...canvasStream.getVideoTracks()];
    if (music) tracks.push(music.track);
    stream = new MediaStream(tracks);

    try {
      recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    } catch {
      music?.stop();
      throw new Error(
        "This browser cannot record canvas video. Try Chrome, Edge or Firefox.",
      );
    }

    const blob = await new Promise<Blob>((resolve, reject) => {
      const current = recorder as MediaRecorder;
      const chunks: Blob[] = [];
      current.ondataavailable = (event) => {
        if (event.data.size > 0) chunks.push(event.data);
      };
      current.onerror = () => reject(new Error("Recording failed. Please try again."));
      current.onstop = () => {
        resolve(new Blob(chunks, { type: "video/webm" }));
      };

      const start = performance.now();
      recordStart = start;

      const drawFrame = () => {
        if (cancelled) return;
        const elapsed = performance.now() - start;
        const index = Math.min(scenes.length - 1, Math.floor(elapsed / sceneDuration));
        const scene = scenes[index];
        const local = (elapsed % sceneDuration) / sceneDuration;

        drawBackground(ctx, width, height, scene, options.style, local, index);

        const enter = easeOutCubic(Math.min(1, local / 0.25));
        const exit = local > 0.8 ? Math.min(1, (1 - local) / 0.2) : 1;
        const alpha = Math.min(enter, exit);

        const fontSize = Math.round(
          width * (scene.text.length > 40 ? 0.062 : 0.085),
        );
        ctx.font = `600 ${fontSize}px Geist, system-ui, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = `rgba(255,255,255,${alpha})`;

        const lines = wrapText(ctx, scene.text, width * 0.8);
        const lineHeight = fontSize * 1.25;
        const textHeight = lines.length * lineHeight;
        const yOffset = (1 - enter) * height * 0.04;

        lines.forEach((line, i) => {
          ctx.fillText(
            line,
            width / 2,
            height / 2 - textHeight / 2 + i * lineHeight + yOffset,
          );
        });

        if (options.showPrompt) {
          ctx.font = `500 ${Math.round(width * 0.016)}px Geist, system-ui, sans-serif`;
          ctx.fillStyle = `rgba(255,255,255,${0.35 * alpha})`;
          ctx.fillText("Generated with Video Studio", width / 2, height - height * 0.06);
        }

        onProgress(Math.min(1, elapsed / total));

        if (elapsed < total) {
          raf = requestAnimationFrame(drawFrame);
        } else {
          current.stop();
        }
      };

      current.start(100);
      raf = requestAnimationFrame(drawFrame);
    });

    music?.stop();
    stream.getTracks().forEach((track) => track.stop());

    const recordedMs = performance.now() - recordStart;
    return fixWebmDuration(blob, recordedMs, { logger: false });
  })();

  return {
    promise,
    cancel: () => {
      cancelled = true;
      cancelAnimationFrame(raf);
      music?.stop();
      try {
        recorder?.stop();
      } catch {
        // recorder already stopped
      }
    },
  };
}

function drawBackground(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  scene: Scene,
  style: VideoStyle,
  local: number,
  index: number,
) {
  const base = ctx.createLinearGradient(0, 0, width, height);
  base.addColorStop(0, `hsl(${scene.hue} 45% 10%)`);
  base.addColorStop(1, `hsl(${scene.hue2} 40% 6%)`);
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, width, height);

  const time = local * Math.PI * 2 + index;
  const blobs = 4;
  for (let i = 0; i < blobs; i++) {
    const phase = time + (i * Math.PI) / blobs;
    const x = width * (0.5 + 0.32 * Math.cos(phase * (i + 1) * 0.6));
    const y = height * (0.5 + 0.3 * Math.sin(phase * (i + 1) * 0.8));
    const radius = Math.min(width, height) * (0.28 + 0.06 * i);
    const hue = (scene.hue + i * 40) % 360;
    const glow = ctx.createRadialGradient(x, y, 0, x, y, radius);
    glow.addColorStop(0, `hsla(${hue} 85% 60% / 0.55)`);
    glow.addColorStop(1, "hsla(0 0% 0% / 0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, width, height);
  }

  if (style === "grid") {
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.lineWidth = Math.max(1, width / 900);
    const cell = width / 16;
    const offset = (local * cell * 2) % cell;
    for (let x = -cell; x < width + cell; x += cell) {
      ctx.beginPath();
      ctx.moveTo(x + offset, 0);
      ctx.lineTo(x + offset, height);
      ctx.stroke();
    }
    for (let y = -cell; y < height + cell; y += cell) {
      ctx.beginPath();
      ctx.moveTo(0, y + offset);
      ctx.lineTo(width, y + offset);
      ctx.stroke();
    }
  }

  if (style === "pulse") {
    const pulse = 0.5 + 0.5 * Math.sin(time);
    ctx.fillStyle = `hsla(${scene.hue2} 90% 65% / ${0.08 + pulse * 0.12})`;
    ctx.fillRect(0, 0, width, height);
  }

  const vignette = ctx.createRadialGradient(
    width / 2,
    height / 2,
    Math.min(width, height) * 0.3,
    width / 2,
    height / 2,
    Math.max(width, height) * 0.75,
  );
  vignette.addColorStop(0, "rgba(0,0,0,0)");
  vignette.addColorStop(1, "rgba(0,0,0,0.55)");
  ctx.fillStyle = vignette;
  ctx.fillRect(0, 0, width, height);
}
