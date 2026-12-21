import { NextResponse } from "next/server";

import { withBrandHeaders } from "@/lib/brand-headers";
import { listRenderJobs, MAX_CONCURRENT_RENDERS } from "@/lib/reel/server/render-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/**
 * What the studio's own services can do right now.
 *
 * This is for the person looking after a running instance: is the render
 * service up, is it busy, and is there room for another render. It says
 * nothing about the project data, which lives in the browser.
 */
export async function GET() {
  const jobs = await listRenderJobs();
  const running = jobs.filter((job) => job.state === "running").length;
  const queued = jobs.filter((job) => job.state === "queued").length;
  const finished = jobs.filter((job) => job.state === "completed").length;

  return NextResponse.json(
    {
      ok: true,
      service: "genyx-reel",
      renders: {
        running,
        queued,
        completed: finished,
        limit: MAX_CONCURRENT_RENDERS,
        available: Math.max(0, MAX_CONCURRENT_RENDERS - running - queued),
      },
      time: new Date().toISOString(),
    },
    {
      status: 200,
      headers: withBrandHeaders({
        "Cache-Control": "no-store",
      }),
    },
  );
}
