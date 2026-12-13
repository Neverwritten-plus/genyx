import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { HoneyStudio } from "@/components/honey-studio";
import { HoneyVisionStudio } from "@/components/honey-vision-studio";
import { VideoStudio } from "@/components/video-studio";

/**
 * The HONEY workbench.
 *
 * It lives in a component rather than in the page so that the page in
 * this app and the page in the HONEY repository itself are the same
 * studio, rather than two copies that drift apart.
 */
export function HoneyHome() {
  return (
    <div className="min-h-screen bg-background px-4 py-12 sm:px-8">
      <main className="mx-auto flex w-full max-w-5xl flex-col gap-10">
        <header className="flex flex-col gap-3">
          <h1 className="text-3xl font-semibold tracking-tight text-foreground sm:text-4xl">
            HONEY Video Studio
          </h1>
          <p className="max-w-2xl text-muted-foreground">
            Render an animated video in your browser, generate every frame from
            scratch with HONEY, our own text-to-video model, or use HONEY
            Vision, which fine-tunes an open-weight video foundation. No API
            keys, nothing leaves this device.
          </p>
        </header>

        <Tabs defaultValue="vision" className="gap-8">
          <TabsList>
            <TabsTrigger value="studio">Browser studio</TabsTrigger>
            <TabsTrigger value="honey">HONEY model</TabsTrigger>
            <TabsTrigger value="vision">HONEY Vision</TabsTrigger>
          </TabsList>

          <TabsContent value="studio">
            <VideoStudio />
          </TabsContent>

          <TabsContent value="honey">
            <HoneyStudio />
          </TabsContent>

          <TabsContent value="vision">
            <HoneyVisionStudio />
          </TabsContent>
        </Tabs>
      </main>
    </div>
  );
}
