/**
 * The job lifecycle.
 *
 * A job is anything that takes long enough to be worth showing: an export,
 * a server-side render. Every job moves through the same five states, and
 * it can always end in failure or cancellation without leaving the project
 * half-changed.
 *
 *   queued -> running -> completed
 *                     -> failed
 *                     -> cancelled
 *
 * The manager is a small in-memory registry. It is not a queue and it does
 * not survive a reload: a job that is interrupted by closing the tab is
 * simply gone, which is the honest thing to say about work that was still
 * running in a browser.
 */

export type JobState = "queued" | "running" | "completed" | "failed" | "cancelled";
export type JobKind = "browser-export" | "server-render";

export type Job = {
  id: string;
  kind: JobKind;
  label: string;
  state: JobState;
  /** 0 to 1, or null when the job cannot say how far along it is. */
  progress: number | null;
  error: string | null;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
  result: unknown | null;
};

export type JobRunnerContext = {
  signal: AbortSignal;
  /** Reports progress as a fraction between 0 and 1. */
  report: (progress: number) => void;
};

export type JobHandle = {
  id: string;
  /** Resolves with the job result, or rejects if the job failed. */
  promise: Promise<unknown>;
  cancel: () => void;
};

export class JobCancelledError extends Error {
  constructor(message = "The job was cancelled.") {
    super(message);
    this.name = "JobCancelledError";
  }
}

export function isJobCancelled(error: unknown) {
  return (
    error instanceof JobCancelledError ||
    (typeof error === "object" &&
      error !== null &&
      "name" in error &&
      (error as { name?: string }).name === "AbortError")
  );
}

type Entry = {
  job: Job;
  controller: AbortController;
  resolve: (value: unknown) => void;
  reject: (error: unknown) => void;
  settled: boolean;
};

export class JobManager {
  private entries = new Map<string, Entry>();
  private listeners = new Set<(jobs: Job[]) => void>();

  private emit() {
    const jobs = this.list();
    for (const listener of this.listeners) listener(jobs);
  }

  /** Every job, newest first. */
  list(): Job[] {
    return Array.from(this.entries.values())
      .map((entry) => entry.job)
      .sort((a, b) => b.createdAt - a.createdAt);
  }

  get(id: string): Job | null {
    return this.entries.get(id)?.job ?? null;
  }

  /** Watches the job list. Returns a function that stops watching. */
  subscribe(listener: (jobs: Job[]) => void): () => void {
    this.listeners.add(listener);
    listener(this.list());
    return () => {
      this.listeners.delete(listener);
    };
  }

  /**
   * Starts a job.
   *
   * The runner is called on the next tick, so the caller can hand back a
   * handle and paint the "queued" state before any work begins.
   */
  start(
    kind: JobKind,
    label: string,
    runner: (context: JobRunnerContext) => Promise<unknown>,
  ): JobHandle {
    const id = `job_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    const controller = new AbortController();

    let resolve!: (value: unknown) => void;
    let reject!: (error: unknown) => void;
    const promise = new Promise<unknown>((res, rej) => {
      resolve = res;
      reject = rej;
    });
    // A job that is cancelled before anybody waits for it must not look
    // like an unhandled rejection. The caller still gets the rejection
    // when it awaits the promise.
    promise.catch(() => undefined);

    const entry: Entry = {
      job: {
        id,
        kind,
        label,
        state: "queued",
        progress: null,
        error: null,
        createdAt: Date.now(),
        startedAt: null,
        finishedAt: null,
        result: null,
      },
      controller,
      resolve,
      reject,
      settled: false,
    };
    this.entries.set(id, entry);
    this.emit();

    const handle: JobHandle = {
      id,
      promise,
      cancel: () => this.cancel(id),
    };

    // The runner is called straight away, so that a job cancelled in the
    // same turn already has its abort listener registered. The state moves
    // to "running" on the next tick, which is when the work really starts.
    let started: Promise<unknown>;
    try {
      started = Promise.resolve(
        runner({
          signal: controller.signal,
          report: (progress: number) => {
            if (entry.settled) return;
            const value = Math.min(1, Math.max(0, progress));
            entry.job.progress = Number.isFinite(value) ? value : null;
            this.emit();
          },
        }),
      );
    } catch (error) {
      started = Promise.reject(error);
    }

    void Promise.resolve().then(async () => {
      if (entry.settled) return;
      entry.job.state = "running";
      entry.job.startedAt = Date.now();
      this.emit();

      try {
        const result = await started;
        if (entry.settled) return;
        entry.settled = true;
        entry.job.state = "completed";
        entry.job.progress = 1;
        entry.job.result = result;
        entry.job.finishedAt = Date.now();
        this.emit();
        entry.resolve(result);
      } catch (error) {
        if (entry.settled) return;
        entry.settled = true;
        const cancelled = controller.signal.aborted || isJobCancelled(error);
        entry.job.state = cancelled ? "cancelled" : "failed";
        entry.job.finishedAt = Date.now();
        entry.job.error = cancelled
          ? null
          : error instanceof Error
            ? error.message
            : "The job failed.";
        this.emit();
        if (cancelled) {
          entry.reject(new JobCancelledError());
        } else {
          entry.reject(error);
        }
      }
    });

    return handle;
  }

  /** Cancels a job. The job stops and reports itself as cancelled. */
  cancel(id: string): boolean {
    const entry = this.entries.get(id);
    if (!entry) return false;
    if (entry.settled) return false;
    entry.settled = true;
    entry.job.state = "cancelled";
    entry.job.finishedAt = Date.now();
    entry.job.error = null;
    entry.controller.abort();
    this.emit();
    entry.reject(new JobCancelledError());
    return true;
  }

  /** Forgets finished jobs, so the list does not grow forever. */
  clearFinished(): void {
    for (const [id, entry] of this.entries) {
      if (entry.settled) this.entries.delete(id);
    }
    this.emit();
  }
}
