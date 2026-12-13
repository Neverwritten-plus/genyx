import { Clapperboard, Cpu, Sparkles, Wand2 } from "lucide-react";

import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { HoneyStudio } from "@/components/honey-studio";
import { HoneyVisionStudio } from "@/components/honey-vision-studio";
import { VideoStudio } from "@/components/video-studio";

const HIGHLIGHTS = [
  { icon: Sparkles, label: "Text to video" },
  { icon: Wand2, label: "Image to video" },
  { icon: Clapperboard, label: "Cinematic camera" },
  { icon: Cpu, label: "Runs on your machine" },
];

/**
 * The HONEY workbench.
 *
 * It lives in a component rather than in the page so that the page in
 * this app and the page in the HONEY repository itself are the same
 * studio, rather than two copies that drift apart.
 */
export function HoneyHome() {
  return (
    <div className="app-backdrop min-h-screen px-4 py-10 sm:px-8 sm:py-14">
      <main className="mx-auto flex w-full max-w-6xl flex-col gap-8">
        <header className="animate-rise flex flex-col gap-5">
          <span className="surface-soft inline-flex w-fit items-center gap-2 rounded-full px-3 py-1 text-xs font-medium text-muted-foreground">
            <span className="relative flex size-2">
              <span className="absolute inline-flex size-full animate-ping rounded-full bg-emerald-400 opacity-60" />
              <span className="relative inline-flex size-2 rounded-full bg-emerald-500" />
            </span>
            Studio ready — no API keys required
          </span>

          <div className="flex flex-col gap-3">
            <h1 className="text-gradient text-4xl font-semibold tracking-tight sm:text-5xl">
              HONEY Video Studio
            </h1>
            <p className="max-w-2xl text-balance text-base leading-relaxed text-muted-foreground sm:text-lg">
              Turn a sentence or a single image into a moving clip. Render an
              animation in your browser, generate every frame from scratch with
              HONEY, or animate a frame with HONEY Vision — nothing leaves this
              device.
            </p>
          </div>

          <ul className="flex flex-wrap gap-2">
            {HIGHLIGHTS.map(({ icon: Icon, label }) => (
              <li
                key={label}
                className="glass-panel flex items-center gap-2 rounded-full px-3 py-1.5 text-xs font-medium text-muted-foreground"
              >
                <Icon className="size-3.5" aria-hidden />
                {label}
              </li>
            ))}
          </ul>
        </header>

        <Tabs defaultValue="vision" className="gap-6">
          <div className="glass-tabbar sticky top-3 z-20 w-fit max-w-full overflow-x-auto rounded-2xl p-1.5">
            <TabsList className="bg-transparent">
              <TabsTrigger value="vision" className="gap-1.5 px-3">
                <Wand2 className="size-4" aria-hidden />
                HONEY Vision
              </TabsTrigger>
              <TabsTrigger value="honey" className="gap-1.5 px-3">
                <Cpu className="size-4" aria-hidden />
                HONEY model
              </TabsTrigger>
              <TabsTrigger value="studio" className="gap-1.5 px-3">
                <Clapperboard className="size-4" aria-hidden />
                Browser studio
              </TabsTrigger>
            </TabsList>
          </div>

          <TabsContent value="vision">
            <HoneyVisionStudio />
          </TabsContent>

          <TabsContent value="honey">
            <HoneyStudio />
          </TabsContent>

          <TabsContent value="studio">
            <VideoStudio />
          </TabsContent>
        </Tabs>
      </main>
    </div>
  );
}
