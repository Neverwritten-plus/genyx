"use client";

import { type Mood, createMusic } from "@/lib/audio";

export type RenderedMusic = {
  blob: Blob;
  /** Seconds of silence at the head of the file, before the first note. */
  lead: number;
};

/**
 * Renders one of the built-in music beds into an audio blob.
 *
 * The generator plays into a MediaStreamDestination, so the same graph that
 * makes the preview audible can be recorded into a file. The result becomes a
 * normal audio asset that can be trimmed like any other track.
 */
export async function renderMusic(
  mood: Mood,
  durationSec: number,
): Promise<RenderedMusic | null> {
  if (typeof MediaRecorder === "undefined") return null;

  const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
    ? "audio/webm;codecs=opus"
    : "audio/webm";

  const seconds = Math.max(4, Math.min(300, durationSec));
  const scenes = Math.max(1, Math.round(seconds / 4));
  const lead = 1;

  const music = await createMusic({
    mood,
    durationSec: seconds,
    scenes,
    sceneDurationSec: seconds / scenes,
    leadSeconds: lead,
  });

  const stream = new MediaStream([music.track]);
  let recorder: MediaRecorder;
  try {
    recorder = new MediaRecorder(stream, { mimeType: mime });
  } catch {
    music.stop();
    stream.getTracks().forEach((track) => track.stop());
    return null;
  }

  const chunks: Blob[] = [];
  recorder.ondataavailable = (event) => {
    if (event.data.size > 0) chunks.push(event.data);
  };
  const finished = new Promise<Blob>((resolve) => {
    recorder.onstop = () =>
      resolve(new Blob(chunks, { type: "audio/webm" }));
  });

  recorder.start(200);
  await new Promise((resolve) =>
    setTimeout(resolve, (seconds + lead + 0.6) * 1000),
  );
  recorder.stop();
  const blob = await finished;

  music.stop();
  stream.getTracks().forEach((track) => track.stop());
  return { blob, lead };
}
