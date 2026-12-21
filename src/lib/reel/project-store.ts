/**
 * The project store: IndexedDB, on this device only.
 *
 * Nothing here talks to a server. A project is a document (the timeline and
 * the media records) and the media itself is a blob, and both live in the
 * browser's own storage. That is the whole point of the media workspace:
 * the user's footage never leaves the machine unless they ask for it to.
 *
 * The database has three stores:
 *
 *   `projects`  one record per project, keyed by its id
 *   `media`     one record per distinct file, keyed by the hash of its bytes
 *   `meta`      small settings, such as which project was open last
 *
 * Media is keyed by content hash rather than by project, so importing the
 * same file into two projects keeps one copy. Deleting a project therefore
 * does not delete media another project still uses; the unreferenced bytes
 * are swept up afterwards by `collectMediaGarbage`.
 */

import {
  CorruptProjectError,
  StorageQuotaError,
  StorageUnavailableError,
} from "./errors";
import {
  parseProjectDocument,
  summarise,
  type ProjectDocument,
  type ProjectSummary,
} from "./project-document";

export const DATABASE_NAME = "genyx-studio";
export const DATABASE_VERSION = 1;

const PROJECT_STORE = "projects";
const MEDIA_STORE = "media";
const META_STORE = "meta";

export type StoredMedia = {
  hash: string;
  blob: Blob;
  size: number;
  mimeType: string;
  createdAt: number;
};

let databasePromise: Promise<IDBDatabase> | null = null;

function isQuotaError(error: unknown) {
  return (
    typeof error === "object" &&
    error !== null &&
    "name" in error &&
    (error as { name?: string }).name === "QuotaExceededError"
  );
}

function request<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("The storage request failed."));
  });
}

/** Opens the database, creating the stores the first time. */
export function openStudioDatabase(): Promise<IDBDatabase> {
  if (databasePromise) return databasePromise;

  databasePromise = new Promise<IDBDatabase>((resolve, reject) => {
    if (typeof indexedDB === "undefined" || indexedDB === null) {
      reject(
        new StorageUnavailableError(
          "This browser is not giving the studio a place to keep projects.",
        ),
      );
      return;
    }

    let open: IDBOpenDBRequest;
    try {
      open = indexedDB.open(DATABASE_NAME, DATABASE_VERSION);
    } catch {
      reject(new StorageUnavailableError());
      return;
    }

    open.onupgradeneeded = () => {
      const db = open.result;
      if (!db.objectStoreNames.contains(PROJECT_STORE)) {
        const projects = db.createObjectStore(PROJECT_STORE, { keyPath: "id" });
        projects.createIndex("updatedAt", "updatedAt");
      }
      if (!db.objectStoreNames.contains(MEDIA_STORE)) {
        db.createObjectStore(MEDIA_STORE, { keyPath: "hash" });
      }
      if (!db.objectStoreNames.contains(META_STORE)) {
        db.createObjectStore(META_STORE, { keyPath: "key" });
      }
    };
    open.onsuccess = () => {
      const db = open.result;
      db.onversionchange = () => db.close();
      resolve(db);
    };
    open.onerror = () => {
      databasePromise = null;
      reject(
        new StorageUnavailableError(
          "The browser refused to open the studio's project storage.",
        ),
      );
    };
    open.onblocked = () => {
      databasePromise = null;
      reject(
        new StorageUnavailableError(
          "Another tab is holding the studio's project storage. Close it and try again.",
        ),
      );
    };
  }).catch((error) => {
    databasePromise = null;
    throw error;
  });

  return databasePromise;
}

/** Forgets the cached handle, so the next call opens the database again. */
export function closeStudioDatabase(): void {
  const pending = databasePromise;
  databasePromise = null;
  void pending
    ?.then((db) => db.close())
    .catch(() => undefined);
}

/**
 * Throws the database away.
 *
 * This is for tests, and for the rare case where the browser's storage has
 * been cleared from under the studio: the next open starts from nothing.
 */
export async function resetStudioDatabase(): Promise<void> {
  closeStudioDatabase();
  if (typeof indexedDB === "undefined" || indexedDB === null) return;
  await new Promise<void>((resolve) => {
    let request: IDBOpenDBRequest;
    try {
      request = indexedDB.deleteDatabase(DATABASE_NAME);
    } catch {
      resolve();
      return;
    }
    request.onsuccess = () => resolve();
    request.onerror = () => resolve();
    request.onblocked = () => resolve();
  });
}

async function withStore<T>(
  names: string[],
  mode: IDBTransactionMode,
  work: (stores: Record<string, IDBObjectStore>) => Promise<T> | T,
): Promise<T> {
  const db = await openStudioDatabase();
  const transaction = db.transaction(names, mode);
  const stores: Record<string, IDBObjectStore> = {};
  for (const name of names) stores[name] = transaction.objectStore(name);

  let result: T;
  try {
    result = await work(stores);
  } catch (error) {
    transaction.abort();
    throw error;
  }

  await new Promise<void>((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onabort = () =>
      reject(
        transaction.error ??
          new StorageUnavailableError("The storage operation did not finish."),
      );
    transaction.onerror = () =>
      reject(transaction.error ?? new StorageUnavailableError());
  });

  return result;
}

function rethrow(error: unknown): never {
  if (isQuotaError(error)) throw new StorageQuotaError();
  throw error;
}

/* ------------------------------------------------------------------ */
/* Projects                                                            */
/* ------------------------------------------------------------------ */

/** Every project on this device, most recently changed first. */
export async function listProjects(): Promise<ProjectSummary[]> {
  try {
    const records = await withStore([PROJECT_STORE], "readonly", async (stores) =>
      request(stores[PROJECT_STORE].getAll() as IDBRequest<unknown[]>),
    );
    const summaries: ProjectSummary[] = [];
    for (const record of records) {
      try {
        const document = parseProjectDocument(record, readId(record));
        summaries.push(summarise(document));
      } catch {
        // A damaged project still shows up in the list, so the user can
        // delete it, but it is described as damaged rather than dropped.
        summaries.push({
          id: readId(record),
          name: "Damaged project",
          createdAt: readNumber(record, "createdAt"),
          updatedAt: readNumber(record, "updatedAt"),
          clipCount: 0,
          assetCount: 0,
          damaged: true,
        });
      }
    }
    return summaries.sort((a, b) => b.updatedAt - a.updatedAt);
  } catch (error) {
    rethrow(error);
  }
}

/** Reads one project, migrating it when it is from an older build. */
export async function readProject(id: string): Promise<ProjectDocument> {
  let record: unknown;
  try {
    record = await withStore([PROJECT_STORE], "readonly", async (stores) =>
      request(stores[PROJECT_STORE].get(id)),
    );
  } catch (error) {
    rethrow(error);
  }
  if (!record) {
    throw new CorruptProjectError(id, "This project is no longer on the device.");
  }
  return parseProjectDocument(record, id);
}

/** Writes a project, replacing whatever was stored under the same id. */
export async function writeProject(document: ProjectDocument): Promise<void> {
  try {
    await withStore([PROJECT_STORE], "readwrite", async (stores) => {
      await request(stores[PROJECT_STORE].put(document));
    });
  } catch (error) {
    rethrow(error);
  }
}

/** Removes a project. The media it used is swept up separately. */
export async function deleteProject(id: string): Promise<void> {
  try {
    await withStore([PROJECT_STORE], "readwrite", async (stores) => {
      await request(stores[PROJECT_STORE].delete(id));
    });
  } catch (error) {
    rethrow(error);
  }
}

/* ------------------------------------------------------------------ */
/* Media                                                               */
/* ------------------------------------------------------------------ */

/** The bytes of a file, if they are still on the device. */
export async function readMedia(hash: string): Promise<StoredMedia | null> {
  try {
    const record = await withStore([MEDIA_STORE], "readonly", async (stores) =>
      request(stores[MEDIA_STORE].get(hash)),
    );
    if (!record) return null;
    const stored = record as Partial<StoredMedia>;
    if (!(stored.blob instanceof Blob)) return null;
    return {
      hash: String(stored.hash ?? hash),
      blob: stored.blob,
      size: Number(stored.size ?? stored.blob.size),
      mimeType: String(stored.mimeType ?? stored.blob.type ?? "application/octet-stream"),
      createdAt: Number(stored.createdAt ?? 0),
    };
  } catch (error) {
    rethrow(error);
  }
}

/**
 * Stores the bytes of a file.
 *
 * The hash is the key, so storing the same file twice keeps one copy. When
 * the device is full this raises `StorageQuotaError` rather than silently
 * dropping the file.
 */
export async function writeMedia(
  hash: string,
  blob: Blob,
  mimeType: string,
): Promise<void> {
  try {
    await withStore([MEDIA_STORE], "readwrite", async (stores) => {
      await request(
        stores[MEDIA_STORE].put({
          hash,
          blob,
          size: blob.size,
          mimeType,
          createdAt: Date.now(),
        }),
      );
    });
  } catch (error) {
    rethrow(error);
  }
}

/** Removes the bytes of a file. */
export async function deleteMedia(hash: string): Promise<void> {
  try {
    await withStore([MEDIA_STORE], "readwrite", async (stores) => {
      await request(stores[MEDIA_STORE].delete(hash));
    });
  } catch (error) {
    rethrow(error);
  }
}

/**
 * Deletes media no project refers to any more.
 *
 * Media is shared by content hash, so a file can only be swept once no
 * project mentions it. The projects are read first; anything that cannot be
 * read is treated as still referring to its media, so a damaged project
 * never costs another project its files.
 */
export async function collectMediaGarbage(): Promise<number> {
  const documents = await withStore([PROJECT_STORE], "readonly", async (stores) =>
    request(stores[PROJECT_STORE].getAll() as IDBRequest<unknown[]>),
  );
  const referenced = new Set<string>();
  for (const record of documents) {
    try {
      const document = parseProjectDocument(record, readId(record));
      for (const asset of document.assets) referenced.add(asset.blobKey);
    } catch {
      // A project that cannot be read might have been using any of the
      // media, so the sweep stops rather than guessing. Keeping a few bytes
      // too long is much cheaper than deleting another project's footage.
      return 0;
    }
  }

  const stored = await withStore([MEDIA_STORE], "readonly", async (stores) =>
    request(stores[MEDIA_STORE].getAll() as IDBRequest<unknown[]>),
  );

  const orphans = stored
    .map((record) => String((record as { hash?: string })?.hash ?? ""))
    .filter((hash) => hash && !referenced.has(hash));

  if (orphans.length === 0) return 0;

  await withStore([MEDIA_STORE], "readwrite", async (stores) => {
    for (const hash of orphans) {
      await request(stores[MEDIA_STORE].delete(hash));
    }
  });
  return orphans.length;
}

/* ------------------------------------------------------------------ */
/* Settings                                                            */
/* ------------------------------------------------------------------ */

/** Remembers which project was open last, so the studio reopens it. */
export async function setLastOpenedProject(id: string): Promise<void> {
  try {
    await withStore([META_STORE], "readwrite", async (stores) => {
      await request(stores[META_STORE].put({ key: "lastOpenedProject", value: id }));
    });
  } catch {
    // A failure to remember is not worth interrupting the user for.
  }
}

/** The project that was open last, if it is still on the device. */
export async function readLastOpenedProject(): Promise<string | null> {
  try {
    const record = await withStore([META_STORE], "readonly", async (stores) =>
      request(stores[META_STORE].get("lastOpenedProject")),
    );
    if (!record) return null;
    const value = (record as { value?: unknown }).value;
    return typeof value === "string" ? value : null;
  } catch {
    return null;
  }
}

/** How much room this device says it has, and how much the studio is using. */
export async function estimateStorage(): Promise<{ usage: number; quota: number }> {
  const storage = typeof navigator !== "undefined" ? navigator.storage : undefined;
  if (!storage || typeof storage.estimate !== "function") {
    return { usage: 0, quota: 0 };
  }
  try {
    const estimate = await storage.estimate();
    return { usage: Number(estimate.usage ?? 0), quota: Number(estimate.quota ?? 0) };
  } catch {
    return { usage: 0, quota: 0 };
  }
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

function readId(record: unknown): string {
  const value = (record as { id?: unknown })?.id;
  return typeof value === "string" ? value : "";
}

function readNumber(record: unknown, key: string): number {
  const value = (record as Record<string, unknown>)?.[key];
  return typeof value === "number" ? value : 0;
}
