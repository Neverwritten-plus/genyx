/**
 * The saved shape of a project.
 *
 * The studio keeps a project in memory as a `Project` (see `lib/editor.ts`).
 * What goes into storage is a versioned document: the same timeline plus the
 * metadata of every media file it uses, so the project can be reopened
 * without asking the user to find their files again.
 *
 * The document never holds the media itself. Media lives in a separate store
 * keyed by its content hash, which is what lets two projects share a file
 * that was imported twice without storing it twice.
 */

import { z } from "zod";

import { CorruptProjectError } from "./errors";

/** The version this build writes. */
export const PROJECT_SCHEMA_VERSION = 1;

const mediaKindSchema = z.enum(["video", "image", "audio"]);
const clipKindSchema = z.enum(["video", "text", "audio"]);
const fitSchema = z.enum(["cover", "contain"]);
const animationSchema = z.enum([
  "none",
  "fade",
  "fade-in",
  "fade-out",
  "zoom-in",
  "zoom-out",
  "slide-up",
  "slide-down",
]);

const cropSchema = z.object({
  top: z.number(),
  right: z.number(),
  bottom: z.number(),
  left: z.number(),
});

const filterSchema = z.object({
  brightness: z.number(),
  contrast: z.number(),
  saturation: z.number(),
  blur: z.number(),
});

const clipSchema = z.object({
  id: z.string().min(1),
  kind: clipKindSchema,
  assetId: z.string().optional(),
  name: z.string(),
  start: z.number().min(0),
  duration: z.number().min(0),
  inPoint: z.number().min(0),
  speed: z.number().positive(),
  scale: z.number().positive(),
  x: z.number(),
  y: z.number(),
  rotation: z.number(),
  crop: cropSchema,
  opacity: z.number().min(0).max(1),
  fit: fitSchema,
  filter: filterSchema,
  volume: z.number().min(0),
  text: z.string(),
  fontSize: z.number().positive(),
  color: z.string(),
  bold: z.boolean(),
  animation: animationSchema,
});

const assetSchema = z.object({
  id: z.string().min(1),
  name: z.string(),
  kind: mediaKindSchema,
  duration: z.number().min(0),
  width: z.number().min(0),
  height: z.number().min(0),
  /** The key of the stored bytes: the project id and the content hash. */
  blobKey: z.string().min(1),
  /** The content hash of the bytes, used to share a file between projects. */
  hash: z.string().min(1),
  size: z.number().min(0),
  mimeType: z.string(),
  /** True for files the studio made (a lip-synced clip, a generated clip). */
  derived: z.boolean(),
  /** The asset this one was made from, when it is derived. */
  sourceAssetId: z.string().optional(),
});

export const projectDocumentSchema = z.object({
  schemaVersion: z.number().int().min(1),
  id: z.string().min(1),
  name: z.string().min(1),
  createdAt: z.number().min(0),
  updatedAt: z.number().min(0),
  width: z.number().int().positive(),
  height: z.number().int().positive(),
  fps: z.number().int().positive(),
  clips: z.array(clipSchema),
  assets: z.array(assetSchema),
});

export type ProjectDocument = z.infer<typeof projectDocumentSchema>;
export type StoredClip = z.infer<typeof clipSchema>;
export type StoredAsset = z.infer<typeof assetSchema>;

export type ProjectSummary = {
  id: string;
  name: string;
  createdAt: number;
  updatedAt: number;
  clipCount: number;
  assetCount: number;
  /** True when the stored project could not be read back. */
  damaged?: boolean;
};

export function summarise(document: ProjectDocument): ProjectSummary {
  return {
    id: document.id,
    name: document.name,
    createdAt: document.createdAt,
    updatedAt: document.updatedAt,
    clipCount: document.clips.length,
    assetCount: document.assets.length,
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Brings a stored record up to the current version.
 *
 * Version 0 is the shape the studio used before projects were saved at
 * all: a name, a size and a list of clips, with no media records. It is
 * upgraded by adding the missing fields. Anything from a newer build is
 * refused rather than guessed at, because reading a future document with
 * today's rules would quietly drop fields.
 */
export function migrateDocument(raw: unknown, projectId = "unknown"): ProjectDocument {
  if (!isRecord(raw)) {
    throw new CorruptProjectError(projectId, "This project is damaged and cannot be opened.");
  }

  let record = raw;
  const version = typeof record.schemaVersion === "number" ? record.schemaVersion : 0;

  if (version > PROJECT_SCHEMA_VERSION) {
    throw new CorruptProjectError(
      projectId,
      "This project was saved by a newer version of the studio.",
    );
  }

  if (version === 0) {
    record = {
      ...record,
      schemaVersion: 1,
      id: typeof record.id === "string" && record.id ? record.id : projectId,
      createdAt: typeof record.createdAt === "number" ? record.createdAt : 0,
      updatedAt: typeof record.updatedAt === "number" ? record.updatedAt : 0,
      assets: Array.isArray(record.assets) ? record.assets : [],
    };
  }

  const result = projectDocumentSchema.safeParse(record);
  if (!result.success) {
    const first = result.error.issues[0];
    const field = first?.path.length ? first.path.join(".") : "the project";
    throw new CorruptProjectError(
      projectId,
      `This project is damaged (${field}) and cannot be opened.`,
    );
  }
  return result.data;
}

/** Reads a stored record, migrating it when it is from an older build. */
export function parseProjectDocument(raw: unknown, projectId = "unknown"): ProjectDocument {
  return migrateDocument(raw, projectId);
}

/** The project as the editor knows it, without the media records. */
export function toProject(document: ProjectDocument) {
  return {
    name: document.name,
    width: document.width,
    height: document.height,
    fps: document.fps,
    clips: document.clips,
  };
}
