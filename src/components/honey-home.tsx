"use client";

import { useState } from "react";
import {
  ArrowRight,
  Bot,
  Clapperboard,
  Cpu,
  Download,
  Image as ImageIcon,
  Music4,
  Palette,
  Play,
  Sparkles,
  Type,
  Wand2,
  X,
} from "lucide-react";

import { HoneyStudio } from "@/components/honey-studio";
import { HoneyVisionStudio } from "@/components/honey-vision-studio";
import { Studio } from "@/components/studio/studio";
import { ThemeToggle } from "@/components/theme-toggle";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

type View = "landing" | "studio" | "vision" | "honey";

const NAV = [
  { label: "Products", href: "#studio" },
  { label: "Features", href: "#features" },
  { label: "AI models", href: "#models" },
  { label: "Pricing", href: "#pricing" },
];

const FEATURES = [
  {
    icon: ImageIcon,
    title: "Media",
    body: "Drop in clips, photos and audio. Trim, split and reorder on a multi-track timeline.",
  },
  {
    icon: Type,
    title: "Text",
    body: "Titles, captions and lower thirds with live typography controls and animation.",
  },
  {
    icon: Music4,
    title: "Audio",
    body: "Mix a voice track with generated music beds, and keep every level under control.",
  },
  {
    icon: Wand2,
    title: "Effects",
    body: "Animate entrances, reframe a shot to any aspect, and adjust light without leaving the tab.",
  },
  {
    icon: Palette,
    title: "Filters",
    body: "One-tap looks — vivid, warm, film, noir — that apply to the selected clip.",
  },
  {
    icon: Bot,
    title: "AI",
    body: "Generate a clip from a prompt, write the script into captions, sync lips to a voice track, or sample HONEY Core locally.",
  },
];

const MODELS = [
  {
    key: "vision" as const,
    icon: Wand2,
    label: "HONEY Vision",
    blurb: "Open-weight foundation",
    title: "Create a clip from a prompt",
    body: "Describe a shot, or start from a single image. HONEY Vision runs an open-weight video foundation (Wan 2.1, 1.3B) on a GPU worker you start yourself, and returns a clip in a few minutes.",
  },
  {
    key: "honey" as const,
    icon: Cpu,
    label: "HONEY Core",
    blurb: "Our own model, on CPU",
    title: "HONEY Core, from scratch",
    body: "A video VAE and a 3D U-Net we trained ourselves on UCF-101 actions, evaluated on clips the model never saw. Smaller and slower than the foundation, and fully local.",
  },
];

/* ------------------------------------------------------------------ */
/* Hero                                                                */
/* ------------------------------------------------------------------ */

function EditorMock() {
  const rail = [ImageIcon, Music4, Type, Wand2, Palette, Bot];
  return (
    <div className="overflow-hidden rounded-2xl border border-black/10 bg-[#0b0b0f] shadow-[0_40px_90px_-40px_rgba(20,10,0,0.6)]">
      <div className="flex items-center gap-2 border-b border-white/10 px-3 py-2">
        <span className="size-2.5 rounded-full bg-[#ff5f57]" />
        <span className="size-2.5 rounded-full bg-[#febc2e]" />
        <span className="size-2.5 rounded-full bg-[#28c840]" />
        <span className="ml-3 font-mono text-[10px] text-white/40">
          honey studio — project
        </span>
      </div>
      <div className="flex h-[320px] sm:h-[380px]">
        <div className="flex w-14 shrink-0 flex-col items-center gap-2 border-r border-white/10 py-3">
          {rail.map((Icon, index) => (
            <span
              key={index}
              className={cn(
                "grid size-8 place-items-center rounded-lg",
                index === 0
                  ? "bg-[#22d3ee]/15 text-[#22d3ee]"
                  : "text-white/35",
              )}
            >
              <Icon className="size-4" />
            </span>
          ))}
        </div>
        <div className="flex min-w-0 flex-1 flex-col">
          <div className="flex min-h-0 flex-1 items-center justify-center bg-[radial-gradient(circle_at_50%_0%,rgba(120,90,255,0.2),transparent_60%)] p-4">
            <div className="aspect-video w-full max-w-[320px] rounded-md bg-gradient-to-br from-[#f59e0b] via-[#b45309] to-[#1c1917] shadow-[0_18px_40px_-20px_rgba(0,0,0,0.9)]" />
          </div>
          <div className="space-y-1.5 border-t border-white/10 bg-[#0e0e13] px-3 py-2.5">
            <div className="h-2.5 w-full rounded-full bg-white/10" />
            <div className="flex gap-1.5">
              <span className="h-6 w-24 rounded bg-[#0284c7]/70" />
              <span className="h-6 w-16 rounded bg-[#7c3aed]/70" />
              <span className="h-6 w-12 rounded bg-[#059669]/70" />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Landing                                                             */
/* ------------------------------------------------------------------ */

function Landing({
  onOpenStudio,
  onOpenModel,
}: {
  onOpenStudio: () => void;
  onOpenModel: (key: "vision" | "honey") => void;
}) {
  return (
    <div className="min-h-screen bg-[linear-gradient(180deg,oklch(0.99_0.01_85)_0%,oklch(0.97_0.02_80)_42%,oklch(0.94_0.04_75)_100%)] text-[oklch(0.22_0.03_70)]">
      {/* Announcement */}
      <div className="flex items-center justify-center gap-2 bg-[linear-gradient(90deg,var(--aurora-3),var(--aurora-2),var(--aurora-1))] px-4 py-2 text-center text-[11px] font-medium text-[oklch(0.18_0.05_70)]">
        <Sparkles className="size-3.5" aria-hidden />
        HONEY Studio 2.0 — AI editing, captions and export, all in your browser.
        <button type="button" className="underline underline-offset-2">
          Try it
        </button>
      </div>

      {/* Nav */}
      <header className="sticky top-0 z-30 border-b border-black/5 bg-white/70 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-6xl items-center gap-6 px-4 sm:px-6">
          <div className="flex items-center gap-2">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src="/honey-mark.png"
              alt="HONEY"
              className="size-8 rounded-xl ring-1 ring-black/10"
            />
            <span className="text-base font-semibold tracking-tight">HONEY</span>
          </div>

          <nav className="hidden items-center gap-1 lg:flex">
            {NAV.map((item) => (
              <a
                key={item.label}
                href={item.href}
                className="rounded-full px-3 py-1.5 text-[13px] font-medium text-[oklch(0.42_0.03_70)] transition hover:bg-black/5 hover:text-[oklch(0.22_0.03_70)]"
              >
                {item.label}
              </a>
            ))}
          </nav>

          <div className="ml-auto flex items-center gap-2">
            <ThemeToggle />
            <Button
              onClick={onOpenStudio}
              className="h-9 rounded-full bg-[oklch(0.2_0.02_70)] px-4 text-xs text-white hover:bg-[oklch(0.28_0.02_70)]"
            >
              Try online
            </Button>
            <Button
              variant="outline"
              onClick={onOpenStudio}
              className="h-9 rounded-full border-black/15 bg-white/70 px-4 text-xs text-[oklch(0.25_0.03_70)] hover:bg-white"
            >
              <Download className="size-3.5" />
              Download
            </Button>
          </div>
        </div>
      </header>

      {/* Hero */}
      <section className="relative overflow-hidden">
        <div className="pointer-events-none absolute inset-0 -z-10">
          <div className="absolute -left-32 top-10 size-[30rem] rounded-full bg-[radial-gradient(circle,var(--aurora-3),transparent_65%)] opacity-45 blur-3xl" />
          <div className="absolute -right-24 top-40 size-[26rem] rounded-full bg-[radial-gradient(circle,var(--aurora-2),transparent_65%)] opacity-40 blur-3xl" />
          <div className="absolute bottom-0 left-1/3 size-[28rem] rounded-full bg-[radial-gradient(circle,var(--aurora-1),transparent_65%)] opacity-35 blur-3xl" />
        </div>

        <div className="mx-auto max-w-6xl px-4 pb-14 pt-16 sm:px-6 sm:pt-24">
          <div className="grid items-center gap-12 lg:grid-cols-[1.05fr_0.95fr]">
            <div>
              <span className="chip">
                <Clapperboard className="size-3.5" aria-hidden />
                Editor + model in one place
              </span>
              <h1 className="mt-5 text-balance text-4xl font-semibold leading-[1.05] tracking-tight sm:text-5xl lg:text-[3.4rem]">
                AI-Powered{" "}
                <span className="text-[oklch(0.72_0.17_68)]">Photo &amp; Video</span>{" "}
                Editor for Everyone
              </h1>
              <p className="mt-5 max-w-xl text-pretty text-[15px] leading-relaxed text-[oklch(0.45_0.03_70)]">
                Everything you need to create trending content for YouTube,
                Instagram and beyond — a full timeline editor, AI generation,
                captions and lip sync, running in your browser.
              </p>

              <div className="mt-8 flex flex-wrap items-center gap-3">
                <Button
                  onClick={onOpenStudio}
                  className="h-11 rounded-full bg-[oklch(0.72_0.17_68)] px-6 text-sm font-semibold text-[oklch(0.2_0.04_60)] shadow-[0_18px_40px_-18px_rgba(220,140,30,0.9)] hover:bg-[oklch(0.76_0.17_68)]"
                >
                  <Play className="size-4 fill-current" />
                  Try online for free
                </Button>
                <Button
                  variant="outline"
                  onClick={onOpenStudio}
                  className="h-11 rounded-full border-black/15 bg-white/70 px-6 text-sm text-[oklch(0.25_0.03_70)] hover:bg-white"
                >
                  Download
                </Button>
              </div>
              <p className="mt-3 text-xs text-[oklch(0.55_0.03_70)]">
                No credit card required · The editor runs in your browser, the
                model runs on your own GPU
              </p>
            </div>

            <div className="lg:pl-6">
              <EditorMock />
            </div>
          </div>
        </div>
      </section>

      {/* Complete AI studio */}
      <section id="studio" className="border-t border-black/5 bg-white/55">
        <div className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-20">
          <div className="max-w-2xl">
            <h2 className="text-3xl font-semibold tracking-tight sm:text-4xl">
              Your Complete AI Studio
            </h2>
            <p className="mt-3 text-[15px] leading-relaxed text-[oklch(0.45_0.03_70)]">
              Cut, caption, colour and generate — without leaving the tab.
              Every tool is wired to the same timeline, so the edit you see is
              the edit you export.
            </p>
          </div>

          <div className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-3" id="features">
            {FEATURES.map((feature) => (
              <article
                key={feature.title}
                className="rounded-2xl border border-black/5 bg-white/70 p-5 shadow-[0_20px_50px_-34px_rgba(30,20,0,0.45)] transition hover:-translate-y-0.5"
              >
                <span className="grid size-10 place-items-center rounded-xl bg-[oklch(0.94_0.05_75)] text-[oklch(0.55_0.16_60)]">
                  <feature.icon className="size-5" />
                </span>
                <h3 className="mt-4 text-base font-semibold">{feature.title}</h3>
                <p className="mt-1.5 text-sm leading-relaxed text-[oklch(0.45_0.03_70)]">
                  {feature.body}
                </p>
              </article>
            ))}
          </div>
        </div>
      </section>

      {/* Models */}
      <section id="models" className="border-t border-black/5">
        <div className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-20">
          <div className="max-w-2xl">
            <h2 className="text-3xl font-semibold tracking-tight sm:text-4xl">
              Two models, one workbench
            </h2>
            <p className="mt-3 text-[15px] leading-relaxed text-[oklch(0.45_0.03_70)]">
              The editor handles the craft. When you need new footage, HONEY
              generates it — either on an open-weight foundation or on the model
              we trained ourselves.
            </p>
          </div>

          <div className="mt-10 grid gap-4 md:grid-cols-2">
            {MODELS.map((model) => (
              <article
                key={model.key}
                className="flex flex-col rounded-2xl border border-black/5 bg-white/70 p-6"
              >
                <span className="chip w-fit">
                  <model.icon className="size-3.5" aria-hidden />
                  {model.label}
                </span>
                <h3 className="mt-4 text-lg font-semibold">{model.title}</h3>
                <p className="mt-2 flex-1 text-sm leading-relaxed text-[oklch(0.45_0.03_70)]">
                  {model.body}
                </p>
                <Button
                  onClick={() => onOpenModel(model.key)}
                  className="mt-5 h-10 w-fit rounded-full bg-[oklch(0.2_0.02_70)] px-5 text-xs text-white hover:bg-[oklch(0.28_0.02_70)]"
                >
                  Open {model.label}
                  <ArrowRight className="size-3.5" />
                </Button>
              </article>
            ))}
          </div>
        </div>
      </section>

      {/* Pricing */}
      <section id="pricing" className="border-t border-black/5 bg-white/55">
        <div className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-20">
          <div className="mx-auto max-w-2xl text-center">
            <h2 className="text-3xl font-semibold tracking-tight sm:text-4xl">
              Free, and it stays free
            </h2>
            <p className="mt-3 text-[15px] leading-relaxed text-[oklch(0.45_0.03_70)]">
              The editor, the timeline and the export run in your browser.
              Bring your own GPU for generation, or run the model on CPU.
            </p>
            <Button
              onClick={onOpenStudio}
              className="mt-7 h-11 rounded-full bg-[oklch(0.72_0.17_68)] px-6 text-sm font-semibold text-[oklch(0.2_0.04_60)] hover:bg-[oklch(0.76_0.17_68)]"
            >
              Open the studio
            </Button>
          </div>
        </div>
      </section>

      <footer className="border-t border-black/5 py-10 text-center text-xs text-[oklch(0.55_0.03_70)]">
        HONEY — open weights, open code, no cloud required.
      </footer>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Home                                                                */
/* ------------------------------------------------------------------ */

export function HoneyHome() {
  const [view, setView] = useState<View>("landing");

  if (view === "studio") {
    return <Studio onExit={() => setView("landing")} />;
  }

  if (view === "vision" || view === "honey") {
    return (
      <div className="min-h-screen">
        <div className="border-b border-black/5 bg-white/70 px-4 py-3 backdrop-blur-xl">
          <div className="mx-auto flex max-w-6xl items-center gap-3">
            <Button
              variant="ghost"
              size="icon"
              onClick={() => setView("landing")}
              className="size-9"
              aria-label="Back to the home page"
            >
              <X className="size-4" />
            </Button>
            <span className="text-sm font-semibold">
              {view === "vision" ? "HONEY Vision" : "HONEY model"}
            </span>
            <Button
              onClick={() => setView("studio")}
              className="ml-auto h-9 rounded-full bg-[oklch(0.2_0.02_70)] px-4 text-xs text-white hover:bg-[oklch(0.28_0.02_70)]"
            >
              Open the editor
            </Button>
          </div>
        </div>
        <div className="mx-auto max-w-6xl px-4 py-8">
          {view === "vision" ? <HoneyVisionStudio /> : <HoneyStudio />}
        </div>
      </div>
    );
  }

  return (
    <Landing
      onOpenStudio={() => setView("studio")}
      onOpenModel={(key) => setView(key)}
    />
  );
}
