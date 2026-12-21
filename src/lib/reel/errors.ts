/**
 * The errors the media workspace can raise.
 *
 * Every one of them carries a stable `code` so the UI can say something
 * useful without parsing a message, and every message is safe to show to a
 * person: nothing here contains a file path, a host name or a stack.
 */

export type StorageErrorCode =
  | "storage-unavailable"
  | "storage-quota"
  | "corrupt-project"
  | "unsupported-media"
  | "media-too-large"
  | "media-unreadable"
  | "render-failed";

export class StorageError extends Error {
  readonly code: StorageErrorCode;

  constructor(code: StorageErrorCode, message: string) {
    super(message);
    this.name = "StorageError";
    this.code = code;
  }
}

/** The browser refused to give us IndexedDB at all. */
export class StorageUnavailableError extends StorageError {
  constructor(message = "This browser is not giving the studio a place to keep projects.") {
    super("storage-unavailable", message);
    this.name = "StorageUnavailableError";
  }
}

/** The device ran out of room for the project or its media. */
export class StorageQuotaError extends StorageError {
  constructor(message = "The device is out of storage space for media.") {
    super("storage-quota", message);
    this.name = "StorageQuotaError";
  }
}

/** A stored project could not be read back. */
export class CorruptProjectError extends StorageError {
  readonly projectId: string;

  constructor(projectId: string, message = "This project is damaged and cannot be opened.") {
    super("corrupt-project", message);
    this.name = "CorruptProjectError";
    this.projectId = projectId;
  }
}

/** The file is not a kind of media the studio knows how to open. */
export class UnsupportedMediaError extends StorageError {
  constructor(message = "That file is not a video, image or audio file the studio can open.") {
    super("unsupported-media", message);
    this.name = "UnsupportedMediaError";
  }
}

/** The file is bigger than the studio is allowed to keep. */
export class MediaTooLargeError extends StorageError {
  constructor(limitBytes: number) {
    super(
      "media-too-large",
      `That file is larger than the ${Math.round(limitBytes / (1024 * 1024))} MB limit.`,
    );
    this.name = "MediaTooLargeError";
  }
}

/** The file looked like media but could not be read. */
export class MediaUnreadableError extends StorageError {
  constructor(message = "That file could not be read. It may be damaged.") {
    super("media-unreadable", message);
    this.name = "MediaUnreadableError";
  }
}

/** A render job failed. */
export class RenderFailedError extends StorageError {
  constructor(message = "The render did not finish.") {
    super("render-failed", message);
    this.name = "RenderFailedError";
  }
}

/**
 * Turns any thrown value into a message that is safe to show.
 *
 * Paths, host names and stack traces are dropped: the studio runs on a
 * shared machine, and an error message is not the place for the layout of
 * the server's disk.
 */
export function describeError(error: unknown): { code: StorageErrorCode; message: string } {
  if (error instanceof StorageError) {
    return { code: error.code, message: error.message };
  }
  if (error instanceof Error) {
    return { code: "render-failed", message: error.message || "Something went wrong." };
  }
  return { code: "render-failed", message: "Something went wrong." };
}
