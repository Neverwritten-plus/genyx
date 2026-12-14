export type MediaKind = "video" | "image" | "audio";
export type ClipKind = "video" | "text" | "audio";

export type Crop = { top: number; right: number; bottom: number; left: number };
export type ClipFilter = {
  brightness: number;
  contrast: number;
  saturation: number;
  blur: number;
};

export type MediaAsset = {
  id: string;
  name: string;
  kind: MediaKind;
  url: string;
  file: File;
  duration: number;
  width: number;
  height: number;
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
};

export type Project = {
  name: string;
  width: number;
  height: number;
  fps: number;
  clips: Clip[];
};

export type MediaElements = Map<string, HTMLVideoElement | HTMLImageElement>;

export const ASPECTS = {
  "16:9": { width: 1280, height: 720, label: "Landscape · 16:9" },
  "9:16": { width: 720, height: 1280, label: "Portrait · 9:16" },
  "1:1": { width: 1080, height: 1080, label: "Square · 1:1" },
  "4:5": { width: 1080, height: 1350, label: "Feed · 4:5" },
} as const;

export type AspectKey = keyof typeof ASPECTS;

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
) {
  const text = clip.text.trim();
  if (!text) return;
  const size = Math.max(10, clip.fontSize * height);
  ctx.save();
  ctx.globalAlpha = clip.opacity;
  ctx.translate(width / 2 + clip.x * width, height / 2 + clip.y * height);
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

function drawMedia(
  ctx: CanvasRenderingContext2D,
  clip: Clip,
  source: HTMLVideoElement | HTMLImageElement,
  width: number,
  height: number,
) {
  const sw =
    source instanceof HTMLVideoElement ? source.videoWidth : source.naturalWidth;
  const sh =
    source instanceof HTMLVideoElement ? source.videoHeight : source.naturalHeight;
  if (!sw || !sh) return;

  const sx = clip.crop.left * sw;
  const sy = clip.crop.top * sh;
  const cropW = Math.max(1, sw * (1 - clip.crop.left - clip.crop.right));
  const cropH = Math.max(1, sh * (1 - clip.crop.top - clip.crop.bottom));

  const cover = Math.max(width / cropW, height / cropH);
  const contain = Math.min(width / cropW, height / cropH);
  const base = (clip.fit === "cover" ? cover : contain) * clip.scale;
  const dw = cropW * base;
  const dh = cropH * base;

  ctx.save();
  ctx.globalAlpha = clip.opacity;
  ctx.filter = filterString(clip.filter);
  ctx.translate(width / 2 + clip.x * width, height / 2 + clip.y * height);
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
    .sort((a, b) => a.start - b.start);

  for (const clip of visible) {
    if (clip.kind === "text") {
      drawText(ctx, clip, project.width, project.height);
      continue;
    }
    if (!clip.assetId) continue;
    const asset = assets.get(clip.assetId);
    const source = media.get(clip.assetId);
    if (!asset || !source) continue;
    drawMedia(ctx, clip, source, project.width, project.height);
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
