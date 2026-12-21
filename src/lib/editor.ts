export type MediaKind = "video" | "image" | "audio";
export type ClipKind = "video" | "text" | "audio";

export type Crop = { top: number; right: number; bottom: number; left: number };
export type ClipFilter = {
  brightness: number;
  contrast: number;
  saturation: number;
  blur: number;
};

export type ClipAnimation =
  | "none"
  | "fade"
  | "fade-in"
  | "fade-out"
  | "zoom-in"
  | "zoom-out"
  | "slide-up"
  | "slide-down";

export const ANIMATIONS: {
  value: ClipAnimation;
  label: string;
  hint: string;
}[] = [
  { value: "none", label: "None", hint: "No animation" },
  { value: "fade", label: "Fade", hint: "Fade in and out" },
  { value: "fade-in", label: "Fade in", hint: "Appear gently" },
  { value: "fade-out", label: "Fade out", hint: "Disappear gently" },
  { value: "zoom-in", label: "Zoom in", hint: "Push in over the clip" },
  { value: "zoom-out", label: "Zoom out", hint: "Pull back over the clip" },
  { value: "slide-up", label: "Slide up", hint: "Rise into place" },
  { value: "slide-down", label: "Slide down", hint: "Drop into place" },
];

export type MediaAsset = {
  id: string;
  name: string;
  kind: MediaKind;
  url: string;
  file: File;
  duration: number;
  width: number;
  height: number;
  /**
   * The hash of the file's bytes, once the media workspace has worked it
   * out. It is what the bytes are stored under, and it is how the studio
   * knows the same file imported twice is only kept once.
   */
  hash?: string;
  /** The media type read from the file's own bytes. */
  mimeType?: string;
  /** True for a file the studio made from another file. */
  derived?: boolean;
  /** The asset this one was made from, when it is derived. */
  sourceAssetId?: string;
};

export type Clip = {
  id: string;
  kind: ClipKind;
  assetId?: string;
  name: string;
  start: number;
  duration: number;
  inPoint: number;
  speed: number;
  scale: number;
  x: number;
  y: number;
  rotation: number;
  crop: Crop;
  opacity: number;
  fit: "cover" | "contain";
  filter: ClipFilter;
  volume: number;
  text: string;
  fontSize: number;
  color: string;
  bold: boolean;
  animation: ClipAnimation;
};

export type Project = {
  name: string;
  width: number;
  height: number;
  fps: number;
  clips: Clip[];
};

export type MediaElements = Map<
  string,
  HTMLVideoElement | HTMLAudioElement | HTMLImageElement
>;

export const ASPECTS = {
  "16:9": { width: 1280, height: 720, label: "Landscape · 16:9" },
  "9:16": { width: 720, height: 1280, label: "Portrait · 9:16" },
  "1:1": { width: 1080, height: 1080, label: "Square · 1:1" },
  "4:5": { width: 1080, height: 1350, label: "Feed · 4:5" },
} as const;

export type AspectKey = keyof typeof ASPECTS;

/**
 * The size a generated clip should be sampled at.
 *
 * The project can be 4K, but the model cannot: Wan 2.1 1.3B was trained at
 * 480x832, and a free T4 runs out of memory well before it reaches a
 * project-sized canvas. So the request keeps the project's shape and is
 * scaled down to what the sampler can actually do — the studio then fits the
 * returned clip into the project like any other import.
 */
export function generationSize(
  width: number,
  height: number,
): { width: number; height: number } {
  const pixels = Math.max(1, width * height);
  const limit = 480 * 832;
  const scale = pixels > limit ? Math.sqrt(limit / pixels) : 1;
  const step = 16;
  const snapped = (value: number) =>
    Math.max(64, Math.round((value * scale) / step) * step);
  return { width: snapped(width), height: snapped(height) };
}

export function uid(prefix = "id") {
  return `${prefix}_${Math.random().toString(36).slice(2, 9)}`;
}

export function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

export const defaultFilter = (): ClipFilter => ({
  brightness: 1,
  contrast: 1,
  saturation: 1,
  blur: 0,
});

export const defaultCrop = (): Crop => ({
  top: 0,
  right: 0,
  bottom: 0,
  left: 0,
});

export function makeAssetClip(asset: MediaAsset, start: number): Clip {
  const isAudio = asset.kind === "audio";
  const duration = isAudio
    ? Math.max(1, asset.duration || 10)
    : asset.kind === "image"
      ? 5
      : Math.max(1, asset.duration || 5);
  return {
    id: uid("clip"),
    kind: isAudio ? "audio" : "video",
    assetId: asset.id,
    name: asset.name,
    start,
    duration,
    inPoint: 0,
    speed: 1,
    scale: 1,
    x: 0,
    y: 0,
    rotation: 0,
    crop: defaultCrop(),
    opacity: 1,
    fit: "cover",
    filter: defaultFilter(),
    volume: 1,
    text: "",
    fontSize: 0.08,
    color: "#ffffff",
    bold: true,
    animation: "none",
  };
}

export function makeTextClip(start: number, text = "Your title"): Clip {
  return {
    id: uid("text"),
    kind: "text",
    name: text.slice(0, 24) || "Title",
    start,
    duration: 3,
    inPoint: 0,
    speed: 1,
    scale: 1,
    x: 0,
    y: 0,
    rotation: 0,
    crop: defaultCrop(),
    opacity: 1,
    fit: "contain",
    filter: defaultFilter(),
    volume: 1,
    text,
    fontSize: 0.09,
    color: "#ffffff",
    bold: true,
    animation: "none",
  };
}

export function projectDuration(project: Project) {
  return project.clips.reduce(
    (max, clip) => Math.max(max, clip.start + clip.duration),
    0,
  );
}

export function clipEnd(clip: Clip) {
  return clip.start + clip.duration;
}

export function activeClips(clips: Clip[], t: number) {
  return clips.filter((clip) => t >= clip.start && t < clipEnd(clip));
}

export function filterString(filter: ClipFilter) {
  const parts = [
    `brightness(${filter.brightness})`,
    `contrast(${filter.contrast})`,
    `saturate(${filter.saturation})`,
  ];
  if (filter.blur > 0) parts.push(`blur(${filter.blur}px)`);
  return parts.join(" ");
}

export type AnimationState = {
  alpha: number;
  scale: number;
  /** Offsets are fractions of the canvas width/height. */
  offsetX: number;
  offsetY: number;
};

function smoothStep(value: number) {
  return value * value * (3 - 2 * value);
}

/** Resolves the entrance/exit motion of a clip at the given playhead time. */
export function animationState(clip: Clip, t: number): AnimationState {
  const state: AnimationState = { alpha: 1, scale: 1, offsetX: 0, offsetY: 0 };
  const animation = clip.animation;
  if (!animation || animation === "none") return state;

  const duration = Math.max(0.001, clip.duration);
  const elapsed = t - clip.start;
  const progress = clamp(elapsed / duration, 0, 1);
  const ramp = Math.min(0.4, duration * 0.4);
  const inPhase = ramp > 0 ? smoothStep(clamp(elapsed / ramp, 0, 1)) : 1;
  const outPhase = ramp > 0 ? smoothStep(clamp((duration - elapsed) / ramp, 0, 1)) : 1;

  switch (animation) {
    case "fade":
      state.alpha = Math.min(inPhase, outPhase);
      break;
    case "fade-in":
      state.alpha = inPhase;
      break;
    case "fade-out":
      state.alpha = outPhase;
      break;
    case "zoom-in":
      state.scale = 1 + 0.14 * progress;
      break;
    case "zoom-out":
      state.scale = 1.14 - 0.14 * progress;
      break;
    case "slide-up":
      state.alpha = inPhase;
      state.offsetY = (1 - inPhase) * 0.12;
      break;
    case "slide-down":
      state.alpha = inPhase;
      state.offsetY = -(1 - inPhase) * 0.12;
      break;
  }
  return state;
}

/**
 * Crop fractions that let a source fill the frame without letterboxing.
 * Used by "smart reframe" and by the fill button in the inspector.
 */
export function fillCrop(
  sourceWidth: number,
  sourceHeight: number,
  targetWidth: number,
  targetHeight: number,
): Crop {
  if (!sourceWidth || !sourceHeight || !targetWidth || !targetHeight) {
    return defaultCrop();
  }
  const sourceRatio = sourceWidth / sourceHeight;
  const targetRatio = targetWidth / targetHeight;

  if (sourceRatio > targetRatio) {
    // Source is wider: crop the sides.
    const keep = targetRatio / sourceRatio;
    const cut = (1 - keep) / 2;
    return { top: 0, right: cut, bottom: 0, left: cut };
  }
  // Source is taller: crop the top and bottom.
  const keep = sourceRatio / targetRatio;
  const cut = (1 - keep) / 2;
  return { top: cut, right: 0, bottom: cut, left: 0 };
}


function wrapText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number,
) {
  const paragraphs = text.split("\n");
  const lines: string[] = [];
  for (const paragraph of paragraphs) {
    const words = paragraph.split(/\s+/).filter(Boolean);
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
    lines.push(current);
  }
  return lines;
}

function drawText(
  ctx: CanvasRenderingContext2D,
  clip: Clip,
  width: number,
  height: number,
  t: number,
) {
  const text = clip.text.trim();
  if (!text) return;
  const anim = animationState(clip, t);
  const size = Math.max(10, clip.fontSize * height);
  ctx.save();
  ctx.globalAlpha = clip.opacity * anim.alpha;
  ctx.translate(
    width / 2 + (clip.x + anim.offsetX) * width,
    height / 2 + (clip.y + anim.offsetY) * height,
  );
  ctx.rotate((clip.rotation * Math.PI) / 180);
  ctx.font = `${clip.bold ? 800 : 500} ${size}px Geist, system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = clip.color;
  ctx.shadowColor = "rgba(0,0,0,0.55)";
  ctx.shadowBlur = size * 0.25;
  const lines = wrapText(ctx, text, width * 0.86);
  const lineHeight = size * 1.2;
  const top = -((lines.length - 1) * lineHeight) / 2;
  lines.forEach((line, index) => {
    ctx.fillText(line, 0, top + index * lineHeight);
  });
  ctx.restore();
}

function mediaSize(source: HTMLVideoElement | HTMLAudioElement | HTMLImageElement) {
  if (source instanceof HTMLVideoElement) {
    return { width: source.videoWidth, height: source.videoHeight };
  }
  if (source instanceof HTMLImageElement) {
    return { width: source.naturalWidth, height: source.naturalHeight };
  }
  return { width: 0, height: 0 };
}

function drawMedia(
  ctx: CanvasRenderingContext2D,
  clip: Clip,
  source: HTMLVideoElement | HTMLAudioElement | HTMLImageElement,
  width: number,
  height: number,
  t: number,
) {
  const { width: sw, height: sh } = mediaSize(source);
  if (!sw || !sh) return;
  if (source instanceof HTMLAudioElement) return;

  const anim = animationState(clip, t);
  const sx = clip.crop.left * sw;
  const sy = clip.crop.top * sh;
  const cropW = Math.max(1, sw * (1 - clip.crop.left - clip.crop.right));
  const cropH = Math.max(1, sh * (1 - clip.crop.top - clip.crop.bottom));

  const cover = Math.max(width / cropW, height / cropH);
  const contain = Math.min(width / cropW, height / cropH);
  const base = (clip.fit === "cover" ? cover : contain) * clip.scale * anim.scale;
  const dw = cropW * base;
  const dh = cropH * base;

  ctx.save();
  ctx.globalAlpha = clip.opacity * anim.alpha;
  ctx.filter = filterString(clip.filter);
  ctx.translate(
    width / 2 + (clip.x + anim.offsetX) * width,
    height / 2 + (clip.y + anim.offsetY) * height,
  );
  ctx.rotate((clip.rotation * Math.PI) / 180);
  try {
    ctx.drawImage(source, sx, sy, cropW, cropH, -dw / 2, -dh / 2, dw, dh);
  } catch {
    // frame not ready yet
  }
  ctx.restore();
}

export function drawFrame(
  ctx: CanvasRenderingContext2D,
  project: Project,
  assets: Map<string, MediaAsset>,
  media: MediaElements,
  t: number,
) {
  ctx.save();
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, project.width, project.height);
  ctx.restore();

  const visible = activeClips(project.clips, t)
    .filter((clip) => clip.kind !== "audio")
    .sort((a, b) => {
      if (a.kind === "text" && b.kind !== "text") return 1;
      if (b.kind === "text" && a.kind !== "text") return -1;
      return a.start - b.start;
    });

  for (const clip of visible) {
    if (clip.kind === "text") {
      drawText(ctx, clip, project.width, project.height, t);
      continue;
    }
    if (!clip.assetId) continue;
    const asset = assets.get(clip.assetId);
    const source = media.get(clip.assetId);
    if (!asset || !source) continue;
    drawMedia(ctx, clip, source, project.width, project.height, t);
  }
}

export function sourceTimeFor(clip: Clip, t: number) {
  return clip.inPoint + (t - clip.start) * clip.speed;
}

export function formatTime(seconds: number) {
  const safe = Math.max(0, seconds);
  const m = Math.floor(safe / 60);
  const s = Math.floor(safe % 60);
  const cs = Math.floor((safe % 1) * 100);
  return `${m}:${String(s).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
}
