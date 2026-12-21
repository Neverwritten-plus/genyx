"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

import { toast } from "sonner";

import {
  ASPECTS,
  type AspectKey,
  type Clip,
  type MediaAsset,
  type MediaElements,
  type Project,
  clipEnd,
  makeAssetClip,
  makeTextClip,
  projectDuration,
} from "@/lib/editor";
import { describeError } from "@/lib/reel/errors";
import { hashBlob, inspectMediaFile } from "@/lib/reel/media-library";
import {
  PROJECT_SCHEMA_VERSION,
  type ProjectDocument,
  type ProjectSummary,
} from "@/lib/reel/project-document";
import {
  collectMediaGarbage,
  deleteProject as deleteProjectRecord,
  listProjects,
  readLastOpenedProject,
  readMedia,
  readProject,
  setLastOpenedProject,
  writeMedia,
  writeProject,
} from "@/lib/reel/project-store";

import { assetFromFile } from "./files";

/** The panels that live in the left rail, in the order CapCut shows them. */
export type StudioTab =
  | "media"
  | "audio"
  | "text"
  | "effects"
  | "filters"
  | "ai";

export const STUDIO_TABS: {
  key: StudioTab;
  label: string;
  hint: string;
}[] = [
  { key: "media", label: "Media", hint: "Your clips and images" },
  { key: "audio", label: "Audio", hint: "Music, voice and sound" },
  { key: "text", label: "Text", hint: "Titles, captions and stickers" },
  { key: "effects", label: "Effects", hint: "Adjust and animate" },
  { key: "filters", label: "Filters", hint: "Looks and colour" },
  { key: "ai", label: "AI", hint: "Generate, caption, lip-sync" },
];

const HISTORY_LIMIT = 60;

function emptyProject(): Project {
  return {
    name: "Untitled project",
    width: ASPECTS["16:9"].width,
    height: ASPECTS["16:9"].height,
    fps: 30,
    clips: [],
  };
}

/** How the studio's own storage is doing. */
export type StorageStatus = {
  /** False when the browser will not give the studio a place to keep work. */
  available: boolean;
  saving: boolean;
  /** When the project was last written, in milliseconds since the epoch. */
  savedAt: number | null;
  /** The last thing that went wrong, in words that are safe to show. */
  error: string | null;
};

export type ImportResult = {
  imported: number;
  problems: string[];
  /** The files that were brought in, in the order they were given. */
  assets: MediaAsset[];
};

export type StudioContextValue = {
  project: Project;
  assets: MediaAsset[];
  assetsMap: Map<string, MediaAsset>;
  clips: Clip[];
  selected: Clip | null;
  selectedId: string | null;
  time: number;
  duration: number;
  playing: boolean;
  zoom: number;
  tab: StudioTab;
  snapping: boolean;
  mediaRef: React.MutableRefObject<MediaElements>;
  setTab: (tab: StudioTab) => void;
  select: (id: string | null) => void;
  seek: (time: number) => void;
  setPlaying: (playing: boolean) => void;
  setZoom: (zoom: number) => void;
  toggleSnapping: () => void;
  setAspect: (aspect: AspectKey) => void;
  renameProject: (name: string) => void;
  newProject: () => Promise<void>;
  updateClip: (id: string, patch: Partial<Clip>) => void;
  addClip: (clip: Clip) => void;
  removeClip: (id: string) => void;
  duplicateClip: (id: string) => void;
  splitAtPlayhead: () => void;
  moveClip: (id: string, start: number) => void;
  trimClip: (id: string, edge: "start" | "end", value: number) => void;
  addAsset: (asset: MediaAsset) => void;
  addAssetToTimeline: (asset: MediaAsset, at?: number) => void;
  /** Takes a file out of this project and frees its bytes if nobody else uses them. */
  removeAsset: (assetId: string) => Promise<void>;
  addTextClip: (text?: string) => void;
  undo: () => void;
  redo: () => void;
  canUndo: boolean;
  canRedo: boolean;
  /** The id of the project that is open, or null before it has loaded. */
  projectId: string | null;
  /** Every project on this device, most recently changed first. */
  projects: ProjectSummary[];
  storage: StorageStatus;
  openProject: (id: string) => Promise<void>;
  deleteProject: (id: string) => Promise<void>;
  saveNow: () => Promise<void>;
  importMediaFiles: (files: File[]) => Promise<ImportResult>;
};

const StudioContext = createContext<StudioContextValue | null>(null);

function buildDocument(
  id: string,
  project: Project,
  assets: MediaAsset[],
  createdAt: number,
): ProjectDocument {
  return {
    schemaVersion: PROJECT_SCHEMA_VERSION,
    id,
    name: project.name,
    createdAt,
    updatedAt: Date.now(),
    width: project.width,
    height: project.height,
    fps: project.fps,
    clips: project.clips,
    assets: assets.map((asset) => ({
      id: asset.id,
      name: asset.name,
      kind: asset.kind,
      duration: asset.duration,
      width: asset.width,
      height: asset.height,
      blobKey: asset.hash ?? "",
      hash: asset.hash ?? "",
      size: asset.file?.size ?? 0,
      mimeType: asset.mimeType ?? asset.file?.type ?? "",
      derived: Boolean(asset.derived),
      sourceAssetId: asset.sourceAssetId,
    })),
  };
}

export function StudioProvider({ children }: { children: ReactNode }) {
  const [project, setProjectState] = useState<Project>(emptyProject);
  const [assets, setAssets] = useState<MediaAsset[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [zoom, setZoom] = useState(72);
  const [tab, setTab] = useState<StudioTab>("media");
  const [snapping, setSnapping] = useState(true);
  const [historyVersion, setHistoryVersion] = useState(0);

  const [projectId, setProjectId] = useState<string | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [storage, setStorage] = useState<StorageStatus>({
    available: true,
    saving: false,
    savedAt: null,
    error: null,
  });

  const past = useRef<Project[]>([]);
  const future = useRef<Project[]>([]);
  const mediaRef = useRef<MediaElements>(new Map());
  const projectRef = useRef(project);
  projectRef.current = project;

  const assetsRef = useRef(assets);
  assetsRef.current = assets;
  const projectIdRef = useRef(projectId);
  projectIdRef.current = projectId;
  const createdAtRef = useRef(Date.now());
  /** Set while a project is being loaded, so loading is not mistaken for editing. */
  const loadingRef = useRef(false);
  /** Resolved once the studio has finished opening the project it was asked for. */
  const readyRef = useRef<Promise<void>>(Promise.resolve());
  const readyResolveRef = useRef<(() => void) | null>(null);
  const readyFlagRef = useRef(false);

  const commit = useCallback((updater: (project: Project) => Project) => {
    const current = projectRef.current;
    const next = updater(current);
    if (next === current) return;
    past.current = [...past.current.slice(-(HISTORY_LIMIT - 1)), current];
    future.current = [];
    projectRef.current = next;
    setProjectState(next);
    setHistoryVersion((version) => version + 1);
  }, []);

  const assetsMap = useMemo(
    () => new Map(assets.map((asset) => [asset.id, asset])),
    [assets],
  );

  const clips = project.clips;
  const selected = useMemo(
    () => project.clips.find((clip) => clip.id === selectedId) ?? null,
    [project.clips, selectedId],
  );

  const duration = useMemo(
    () => Math.max(projectDuration(project), 1),
    [project],
  );

  /* ---------------------------------------------------------------- */
  /* Storage                                                           */
  /* ---------------------------------------------------------------- */

  /** Replaces what is on screen with a project from storage. */
  const loadProjectInto = useCallback(async (id: string) => {
    const document = await readProject(id);

    const restored: MediaAsset[] = [];
    let missing = 0;
    for (const record of document.assets) {
      const stored = await readMedia(record.blobKey);
      if (!stored) {
        missing += 1;
        continue;
      }
      const file = new File([stored.blob], record.name, {
        type: stored.mimeType || record.mimeType,
      });
      restored.push({
        id: record.id,
        name: record.name,
        kind: record.kind,
        url: URL.createObjectURL(file),
        file,
        duration: record.duration,
        width: record.width,
        height: record.height,
        hash: record.hash,
        mimeType: record.mimeType || stored.mimeType,
        derived: record.derived,
        sourceAssetId: record.sourceAssetId,
      });
    }

    loadingRef.current = true;
    past.current = [];
    future.current = [];
    const next: Project = {
      name: document.name,
      width: document.width,
      height: document.height,
      fps: document.fps,
      clips: document.clips as Clip[],
    };
    projectRef.current = next;
    setProjectState(next);
    setHistoryVersion((version) => version + 1);
    setSelectedId(null);
    setTime(0);
    setPlaying(false);

    for (const asset of assetsRef.current) URL.revokeObjectURL(asset.url);
    setAssets(restored);

    createdAtRef.current = document.createdAt || Date.now();
    setProjectId(document.id);
    projectIdRef.current = document.id;
    await setLastOpenedProject(document.id);

    setStorage({
      available: true,
      saving: false,
      savedAt: document.updatedAt || null,
      error: missing
        ? `${missing} of the media files in this project could not be found on this device.`
        : null,
    });
    loadingRef.current = false;
  }, []);

  /** Starts an empty project and writes it down. */
  const createEmptyProject = useCallback(async () => {
    const id = `project_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    const created = Date.now();
    const document = buildDocument(id, emptyProject(), [], created);
    await writeProject(document);
    await setLastOpenedProject(id);

    loadingRef.current = true;
    past.current = [];
    future.current = [];
    const next = emptyProject();
    projectRef.current = next;
    setProjectState(next);
    setHistoryVersion((version) => version + 1);
    setSelectedId(null);
    setTime(0);
    setPlaying(false);
    for (const asset of assetsRef.current) URL.revokeObjectURL(asset.url);
    setAssets([]);
    createdAtRef.current = created;
    setProjectId(id);
    projectIdRef.current = id;
    setStorage({ available: true, saving: false, savedAt: created, error: null });
    loadingRef.current = false;
  }, []);

  /**
   * Makes sure every asset in the list has its bytes on the device.
   *
   * The hash is what the bytes are stored under, so an asset whose bytes are
   * already there is left alone. An asset without them is hashed and written,
   * unless the very same bytes are already there under another name.
   */
  const storeMedia = useCallback(async (list: MediaAsset[]) => {
    const result = [...list];
    let changed = false;
    for (let index = 0; index < result.length; index += 1) {
      const asset = result[index];
      if (!asset.file) continue;
      const hash = asset.hash ?? (await hashBlob(asset.file));
      const existing = await readMedia(hash);
      if (!existing) {
        await writeMedia(hash, asset.file, asset.mimeType ?? asset.file.type ?? "");
      }
      if (hash !== asset.hash || asset.mimeType === undefined) {
        result[index] = {
          ...asset,
          hash,
          mimeType: asset.mimeType ?? asset.file.type ?? "",
        };
        changed = true;
      }
    }
    if (changed) {
      const byId = new Map(result.map((asset) => [asset.id, asset]));
      setAssets((current) => current.map((asset) => byId.get(asset.id) ?? asset));
    }
    return result;
  }, []);

  /** Writes the open project down. */
  const saveNow = useCallback(async () => {
    const id = projectIdRef.current;
    if (!id) return;
    setStorage((status) => ({ ...status, saving: true }));
    try {
      const withHashes = await storeMedia(assetsRef.current);
      await writeProject(
        buildDocument(id, projectRef.current, withHashes, createdAtRef.current),
      );
      setStorage((status) => ({
        ...status,
        saving: false,
        savedAt: Date.now(),
        error: null,
      }));
    } catch (error) {
      const message = describeError(error).message;
      setStorage((status) => ({
        ...status,
        saving: false,
        error: message,
      }));
      // The work is still in the studio; it is only the writing down of it
      // that failed, and the person needs to know that.
      toast.error(message);
    }
  }, [storeMedia]);

  /* ---------------------------------------------------------------- */
  /* Editing                                                           */
  /* ---------------------------------------------------------------- */

  const updateClip = useCallback(
    (id: string, patch: Partial<Clip>) => {
      commit((current) => ({
        ...current,
        clips: current.clips.map((clip) =>
          clip.id === id ? { ...clip, ...patch } : clip,
        ),
      }));
    },
    [commit],
  );

  const addClip = useCallback(
    (clip: Clip) => {
      commit((current) => ({ ...current, clips: [...current.clips, clip] }));
      setSelectedId(clip.id);
    },
    [commit],
  );

  const removeClip = useCallback(
    (id: string) => {
      commit((current) => ({
        ...current,
        clips: current.clips.filter((clip) => clip.id !== id),
      }));
      setSelectedId((current) => (current === id ? null : current));
    },
    [commit],
  );

  const duplicateClip = useCallback(
    (id: string) => {
      commit((current) => {
        const clip = current.clips.find((item) => item.id === id);
        if (!clip) return current;
        const copy: Clip = {
          ...clip,
          id: `${clip.kind}_${Math.random().toString(36).slice(2, 9)}`,
          start: clipEnd(clip),
        };
        return { ...current, clips: [...current.clips, copy] };
      });
    },
    [commit],
  );

  const splitAtPlayhead = useCallback(() => {
    const cut = time;
    const current = projectRef.current;
    const next: Clip[] = [];
    let created: string | null = null;

    for (const clip of current.clips) {
      if (cut > clip.start + 0.05 && cut < clipEnd(clip) - 0.05) {
        const left: Clip = { ...clip, duration: cut - clip.start };
        const rightId = `${clip.kind}_${Math.random().toString(36).slice(2, 9)}`;
        const right: Clip = {
          ...clip,
          id: rightId,
          start: cut,
          duration: clipEnd(clip) - cut,
          inPoint: clip.inPoint + (cut - clip.start) * clip.speed,
        };
        next.push(left, right);
        created = rightId;
      } else {
        next.push(clip);
      }
    }

    if (!created) return;
    commit((state) => ({ ...state, clips: next }));
    setSelectedId(created);
  }, [commit, time]);

  const moveClip = useCallback(
    (id: string, start: number) => {
      commit((current) => ({
        ...current,
        clips: current.clips.map((clip) =>
          clip.id === id ? { ...clip, start: Math.max(0, start) } : clip,
        ),
      }));
    },
    [commit],
  );

  const trimClip = useCallback(
    (id: string, edge: "start" | "end", value: number) => {
      commit((current) => ({
        ...current,
        clips: current.clips.map((clip) => {
          if (clip.id !== id) return clip;
          if (edge === "start") {
            const max = clipEnd(clip) - 0.2;
            const start = Math.min(Math.max(0, value), max);
            const delta = start - clip.start;
            return {
              ...clip,
              start,
              duration: clip.duration - delta,
              inPoint: Math.max(0, clip.inPoint + delta * clip.speed),
            };
          }
          const start = Math.max(clip.start + 0.2, value);
          return { ...clip, duration: start - clip.start };
        }),
      }));
    },
    [commit],
  );

  const addAsset = useCallback((asset: MediaAsset) => {
    const add = () =>
      setAssets((current) =>
        current.some((item) => item.id === asset.id) ? current : [...current, asset],
      );
    // A file brought in before the studio has opened its project waits, so it
    // is not lost when the project on disk takes its place.
    if (readyFlagRef.current) {
      add();
      return;
    }
    void readyRef.current.then(add);
  }, []);

  const addAssetToTimeline = useCallback(
    (asset: MediaAsset, at?: number) => {
      const clip = makeAssetClip(asset, at ?? time);
      addClip(clip);
    },
    [addClip, time],
  );

  /**
   * Takes a file out of this project.
   *
   * The clips that use it go with it, so the timeline cannot be left pointing
   * at a file that is no longer there. The bytes are only freed once no
   * project refers to them any more, so a file another project is using is
   * kept.
   */
  const removeAsset = useCallback(
    async (assetId: string) => {
      const asset = assetsRef.current.find((item) => item.id === assetId);
      if (!asset) return;

      commit((current) => ({
        ...current,
        clips: current.clips.filter((clip) => clip.assetId !== assetId),
      }));
      setSelectedId((current) => {
        if (!current) return null;
        return projectRef.current.clips.some((clip) => clip.id === current)
          ? current
          : null;
      });
      mediaRef.current.delete(assetId);
      if (asset.url) URL.revokeObjectURL(asset.url);
      const remaining = assetsRef.current.filter((item) => item.id !== assetId);
      assetsRef.current = remaining;
      setAssets(remaining);

      await saveNow();
      try {
        const swept = await collectMediaGarbage();
        if (swept > 0) {
          toast.success(
            swept === 1
              ? "The file was removed from the device."
              : `${swept} files were removed from the device.`,
          );
        } else if (asset.hash && (await readMedia(asset.hash))) {
          // The bytes are still here because another project is using the
          // same file, and the person should be told rather than left
          // wondering why the space was not freed.
          toast.info("The file was removed here, and kept for another project.");
        }
      } catch (error) {
        toast.error(describeError(error).message);
      }
    },
    [commit, mediaRef, saveNow],
  );

  const addTextClip = useCallback(
    (text?: string) => {
      addClip(makeTextClip(time, text));
    },
    [addClip, time],
  );

  const setAspect = useCallback(
    (aspect: AspectKey) => {
      const size = ASPECTS[aspect];
      commit((current) => ({
        ...current,
        width: size.width,
        height: size.height,
      }));
    },
    [commit],
  );

  const renameProject = useCallback(
    (name: string) => {
      commit((current) => ({ ...current, name }));
    },
    [commit],
  );

  /** Starts a new, separate project. */
  const newProject = useCallback(async () => {
    try {
      await createEmptyProject();
      setProjects(await listProjects());
    } catch (error) {
      setStorage((status) => ({
        ...status,
        error: describeError(error).message,
      }));
    }
  }, [createEmptyProject]);

  const openProject = useCallback(
    async (id: string) => {
      try {
        await loadProjectInto(id);
      } catch (error) {
        setStorage((status) => ({
          ...status,
          error: describeError(error).message,
        }));
        throw error;
      }
    },
    [loadProjectInto],
  );

  const deleteProject = useCallback(
    async (id: string) => {
      try {
        await deleteProjectRecord(id);
        await collectMediaGarbage();
        const list = await listProjects();
        setProjects(list);
        if (id === projectIdRef.current) {
          await createEmptyProject();
          setProjects(await listProjects());
        }
      } catch (error) {
        setStorage((status) => ({
          ...status,
          error: describeError(error).message,
        }));
      }
    },
    [createEmptyProject],
  );

  /**
   * Checks a file and brings it into the project.
   *
   * A file that is not media, or one that is larger than the studio keeps,
   * is refused with a reason; the rest are added to the library.
   */
  const importMediaFiles = useCallback(
    async (files: File[]): Promise<ImportResult> => {
      // Wait until the studio has finished opening the project it was asked
      // for. Otherwise the imported files would be put into a project that is
      // about to be replaced by the one on disk, and would quietly vanish.
      await readyRef.current;

      const created: MediaAsset[] = [];
      const problems: string[] = [];

      for (const file of files) {
        try {
          const info = await inspectMediaFile(file);
          const asset = await assetFromFile(file, info.kind);
          if (!asset) {
            problems.push(`${file.name} could not be opened.`);
            continue;
          }
          created.push({
            ...asset,
            hash: info.hash,
            mimeType: info.mimeType,
          });
        } catch (error) {
          problems.push(`${file.name}: ${describeError(error).message}`);
        }
      }

      for (const asset of created) addAsset(asset);
      return { imported: created.length, problems, assets: created };
    },
    [addAsset],
  );

  const undo = useCallback(() => {
    const previous = past.current.pop();
    if (!previous) return;
    future.current = [...future.current, projectRef.current];
    projectRef.current = previous;
    setProjectState(previous);
    setHistoryVersion((version) => version + 1);
  }, []);

  const redo = useCallback(() => {
    const next = future.current.pop();
    if (!next) return;
    past.current = [...past.current, projectRef.current];
    projectRef.current = next;
    setProjectState(next);
    setHistoryVersion((version) => version + 1);
  }, []);

  /* ---------------------------------------------------------------- */
  /* Loading and saving                                                */
  /* ---------------------------------------------------------------- */

  useEffect(() => {
    let cancelled = false;
    // Anything that changes the studio waits for this, so work cannot be
    // started before the project on screen is the one that has been loaded.
    readyRef.current = new Promise<void>((resolve) => {
      readyResolveRef.current = resolve;
    });
    void (async () => {
      try {
        const list = await listProjects();
        if (cancelled) return;
        setProjects(list);
        const lastId = await readLastOpenedProject();
        const target = list.find((entry) => entry.id === lastId) ?? list[0] ?? null;
        if (target) {
          await loadProjectInto(target.id);
        } else {
          await createEmptyProject();
          if (cancelled) return;
          setProjects(await listProjects());
        }
      } catch (error) {
        if (cancelled) return;
        const message = describeError(error).message;
        setStorage({
          available: false,
          saving: false,
          savedAt: null,
          error: message,
        });
        // A device that cannot store projects is something the person has
        // to be told about, not something to fail quietly.
        toast.error(message);
      } finally {
        // The studio is ready, even if what it found was a problem: work can
        // still be done, and the person has been told about it.
        readyFlagRef.current = true;
        readyResolveRef.current?.();
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [createEmptyProject, loadProjectInto]);

  // Everything that changes the project is written down a moment later, so
  // a burst of edits is one write rather than a dozen. The status turns to
  // "saving" at once, so it never claims to be saved while a change is still
  // waiting to be written.
  useEffect(() => {
    if (!projectId || loadingRef.current) return;
    setStorage((status) => ({ ...status, saving: true, savedAt: null }));
    const timer = setTimeout(() => {
      void saveNow();
    }, 800);
    return () => clearTimeout(timer);
  }, [assets, project, projectId, saveNow]);

  const value = useMemo<StudioContextValue>(
    () => ({
      project,
      assets,
      assetsMap,
      clips,
      selected,
      selectedId,
      time,
      duration,
      playing,
      zoom,
      tab,
      snapping,
      mediaRef,
      setTab,
      select: setSelectedId,
      seek: setTime,
      setPlaying,
      setZoom,
      toggleSnapping: () => setSnapping((current) => !current),
      setAspect,
      renameProject,
      newProject,
      updateClip,
      addClip,
      removeClip,
      duplicateClip,
      splitAtPlayhead,
      moveClip,
      trimClip,
      addAsset,
      addAssetToTimeline,
      removeAsset,
      addTextClip,
      undo,
      redo,
      canUndo: past.current.length > 0,
      canRedo: future.current.length > 0,
      projectId,
      projects,
      storage,
      openProject,
      deleteProject,
      saveNow,
      importMediaFiles,
    }),
    [
      project,
      assets,
      assetsMap,
      clips,
      selected,
      selectedId,
      time,
      duration,
      playing,
      zoom,
      tab,
      snapping,
      setAspect,
      renameProject,
      newProject,
      updateClip,
      addClip,
      removeClip,
      duplicateClip,
      splitAtPlayhead,
      moveClip,
      trimClip,
      addAsset,
      addAssetToTimeline,
      removeAsset,
      addTextClip,
      undo,
      redo,
      historyVersion,
      projectId,
      projects,
      storage,
      openProject,
      deleteProject,
      saveNow,
      importMediaFiles,
    ],
  );

  return (
    <StudioContext.Provider value={value}>{children}</StudioContext.Provider>
  );
}

export function useStudio() {
  const value = useContext(StudioContext);
  if (!value) {
    throw new Error("useStudio must be used inside a StudioProvider");
  }
  return value;
}
