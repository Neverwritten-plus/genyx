"use client";

import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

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
  newProject: () => void;
  updateClip: (id: string, patch: Partial<Clip>) => void;
  addClip: (clip: Clip) => void;
  removeClip: (id: string) => void;
  duplicateClip: (id: string) => void;
  splitAtPlayhead: () => void;
  moveClip: (id: string, start: number) => void;
  trimClip: (id: string, edge: "start" | "end", value: number) => void;
  addAsset: (asset: MediaAsset) => void;
  addAssetToTimeline: (asset: MediaAsset, at?: number) => void;
  addTextClip: (text?: string) => void;
  undo: () => void;
  redo: () => void;
  canUndo: boolean;
  canRedo: boolean;
};

const StudioContext = createContext<StudioContextValue | null>(null);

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

  const past = useRef<Project[]>([]);
  const future = useRef<Project[]>([]);
  const mediaRef = useRef<MediaElements>(new Map());
  const projectRef = useRef(project);
  projectRef.current = project;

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
    setAssets((current) =>
      current.some((item) => item.id === asset.id) ? current : [...current, asset],
    );
  }, []);

  const addAssetToTimeline = useCallback(
    (asset: MediaAsset, at?: number) => {
      const clip = makeAssetClip(asset, at ?? time);
      addClip(clip);
    },
    [addClip, time],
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

  const newProject = useCallback(() => {
    commit(() => ({ ...emptyProject(), name: "Untitled project" }));
    setSelectedId(null);
    setTime(0);
    setPlaying(false);
  }, [commit]);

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
      addTextClip,
      undo,
      redo,
      canUndo: past.current.length > 0,
      canRedo: future.current.length > 0,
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
      addTextClip,
      undo,
      redo,
      historyVersion,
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
