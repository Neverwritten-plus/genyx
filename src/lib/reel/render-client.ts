/**
 * The browser side of the server render.
 *
 * The studio keeps two ways of writing a file:
 *
 *   - the browser export, which records the canvas in real time. It is
 *     quick and needs nothing from the server.
 *   - the server render, which sends the timeline and its media to the
 *     local server and gets a properly encoded file back.
 *
 * The second one is the one that can be cancelled while it runs, and the
 * one that produces a file whose length matches the timeline exactly. The
 * server only ever sees the files of the project being rendered, and only
 * because the person in front of the browser asked it to.
 */

export type RenderPlanInput = {
  width: number;
  height: number;
  fps: number;
  clips: unknown[];
  media?: Record<string, string>;
};

export type ServerRenderState =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export type ServerRenderStatus = {
  jobId: string;
  state: ServerRenderState;
  progress: number | null;
  error: string | null;
  bytes: number | null;
  duration: number | null;
};

export type RenderMediaFile = {
  assetId: string;
  file: File;
};

/** Starts a render. Returns the job the studio can watch. */
export async function startServerRender(
  plan: RenderPlanInput,
  media: RenderMediaFile[],
): Promise<string> {
  const form = new FormData();
  form.append("plan", JSON.stringify(plan));
  for (const item of media) {
    form.append(`media:${item.assetId}`, item.file, item.file.name);
  }

  const response = await fetch("/api/reel/render", { method: "POST", body: form });
  const payload = (await response.json().catch(() => null)) as {
    jobId?: string;
    error?: string;
  } | null;

  if (!response.ok || !payload?.jobId) {
    throw new Error(payload?.error ?? "The render could not be started.");
  }
  return payload.jobId;
}

/** Asks the server how the render is doing. */
export async function readServerRender(jobId: string): Promise<ServerRenderStatus> {
  const response = await fetch(`/api/reel/render?job=${encodeURIComponent(jobId)}`, {
    cache: "no-store",
  });
  const payload = (await response.json().catch(() => null)) as ServerRenderStatus | null;
  if (!response.ok || !payload) {
    throw new Error("The render could not be reached.");
  }
  return payload;
}

/** Stops a render. The server deletes everything it had written. */
export async function cancelServerRender(jobId: string): Promise<void> {
  await fetch(`/api/reel/render?job=${encodeURIComponent(jobId)}`, { method: "DELETE" });
}

/** The finished file. */
export async function fetchServerRender(jobId: string): Promise<Blob> {
  const response = await fetch(
    `/api/reel/render?job=${encodeURIComponent(jobId)}&file=1`,
    { cache: "no-store" },
  );
  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as { error?: string } | null;
    throw new Error(payload?.error ?? "The finished file could not be fetched.");
  }
  return response.blob();
}

/**
 * Follows a render until it finishes.
 *
 * The callback is called with the latest state. The wait is cancelled when
 * the signal is aborted, which is what the studio does when the person
 * presses cancel.
 */
export async function followServerRender(
  jobId: string,
  onProgress: (status: ServerRenderStatus) => void,
  signal?: AbortSignal,
): Promise<ServerRenderStatus> {
  for (;;) {
    if (signal?.aborted) {
      await cancelServerRender(jobId);
      throw new DOMException("The render was cancelled.", "AbortError");
    }
    const status = await readServerRender(jobId);
    onProgress(status);
    if (status.state === "completed") return status;
    if (status.state === "failed") {
      throw new Error(status.error ?? "The render did not finish.");
    }
    if (status.state === "cancelled") {
      throw new DOMException("The render was cancelled.", "AbortError");
    }
    await new Promise((resolve) => setTimeout(resolve, 700));
  }
}
