"use client";

import { useState } from "react";
import {
  Clapperboard,
  Cpu,
  ShieldCheck,
  Sparkles,
  Wand2,
} from "lucide-react";

import { HoneyStudio } from "@/components/honey-studio";
import { HoneyVisionStudio } from "@/components/honey-vision-studio";
import { VideoStudio } from "@/components/video-studio";
import { ThemeToggle } from "@/components/theme-toggle";
import { cn } from "@/lib/utils";

type StudioKey = "vision" | "honey" | "browser";

const STUDIOS: {
  key: StudioKey;
  label: string;
  blurb: string;
  icon: typeof Wand2;
  title: string;
  description: string;
}[] = [
  {
    key: "vision",
    label: "HONEY Vision",
    blurb: "Open-weight foundation",
    icon: Wand2,
    title: "Create a clip",
    description:
      "Describe a shot, or start from a single image. HONEY Vision runs an open-weight video foundation and returns a clip in a few minutes.",
  },
  {
    key: "honey",
    label: "HONEY model",
    blurb: "Our own model, on CPU",
    icon: Cpu,
    title: "HONEY, from scratch",
    description:
      "Every frame synthesised by our own model. Smaller and slower than the foundation, and fully local.",
  },
  {
    key: "browser",
    label: "Video editor",
    blurb: "Timeline, no model",
    icon: Clapperboard,
    title: "Edit like a studio",
    description:
      "A multi-track timeline that runs in the tab: import clips, trim, split, crop, add titles and filters, sync lips to a voice track, then export.",
  },
];

export function HoneyHome() {
  const [active, setActive] = useState<StudioKey>("vision");
  const studio = STUDIOS.find((item) => item.key === active) ?? STUDIOS[0];

  return (
    <div className="app-shell flex min-h-screen flex-col lg:flex-row">
      {/* ---------------------------------------------------------------- */}
      {/* Sidebar                                                          */}
      {/* ---------------------------------------------------------------- */}
      <aside className="glass-panel sticky top-0 z-30 flex shrink-0 items-center gap-3 px-4 py-3 lg:m-3 lg:h-[calc(100vh-1.5rem)] lg:w-64 lg:flex-col lg:items-stretch lg:rounded-3xl lg:px-3 lg:py-5">
        <div className="flex items-center gap-2.5 lg:px-2 lg:pb-5">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src="/honey-mark.png"
            alt="HONEY AI Video"
            className="size-11 shrink-0 rounded-[0.95rem] ring-1 ring-[var(--glass-border)] shadow-[0_10px_28px_-12px_color-mix(in_oklch,var(--aurora-2)_65%,transparent)]"
          />
          <div className="leading-tight">
            <p className="text-sm font-semibold tracking-tight">HONEY Studio</p>
            <p className="text-[11px] text-muted-foreground">AI video workbench</p>
          </div>
        </div>

        <nav
          aria-label="Studios"
          className="ml-auto flex items-center gap-1 overflow-x-auto lg:ml-0 lg:flex-col lg:items-stretch lg:gap-1"
        >
          {STUDIOS.map(({ key, label, blurb, icon: Icon }) => (
            <button
              key={key}
              type="button"
              onClick={() => setActive(key)}
              aria-current={active === key ? "page" : undefined}
              className={cn(
                "nav-item whitespace-nowrap",
                active === key && "nav-item-active",
              )}
            >
              <Icon className="size-4 shrink-0" aria-hidden />
              <span className="flex flex-col items-start leading-tight">
                <span>{label}</span>
                <span className="hidden text-[11px] font-normal opacity-70 lg:block">
                  {blurb}
                </span>
              </span>
            </button>
          ))}
        </nav>

        <div className="ml-2 lg:hidden">
          <ThemeToggle />
        </div>

        <div className="mt-auto hidden lg:flex lg:flex-col lg:gap-3">
          <ThemeToggle className="self-start" />
          <div className="surface-soft flex items-start gap-2.5 rounded-2xl p-3">
            <ShieldCheck
              className="mt-0.5 size-4 shrink-0 text-emerald-500"
              aria-hidden
            />
            <div className="space-y-0.5">
              <p className="text-xs font-medium">Private by default</p>
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                No API keys. Clips are generated here and handed straight back
                to your browser.
              </p>
            </div>
          </div>
        </div>
      </aside>

      {/* ---------------------------------------------------------------- */}
      {/* Main                                                             */}
      {/* ---------------------------------------------------------------- */}
      <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
        <header className="animate-rise flex flex-col gap-2">
          <div className="flex items-center gap-2 text-xs font-medium text-muted-foreground">
            <Sparkles className="size-3.5 text-[var(--aurora-2)]" aria-hidden />
            {studio.label}
          </div>
          <h1 className="text-gradient text-3xl font-semibold tracking-tight sm:text-4xl">
            {studio.title}
          </h1>
          <p className="max-w-2xl text-sm leading-relaxed text-muted-foreground">
            {studio.description}
          </p>
        </header>

        <div key={active} className="animate-rise">
          {active === "vision" && <HoneyVisionStudio />}
          {active === "honey" && <HoneyStudio />}
          {active === "browser" && <VideoStudio />}
        </div>
      </main>
    </div>
  );
}
