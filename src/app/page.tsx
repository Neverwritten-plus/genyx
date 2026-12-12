import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { HoneyStudio } from "@/components/honey-studio";
import { VideoStudio } from "@/components/video-studio";

export default function Home() {
  return (
    <div className="min-h-screen bg-background px-4 py-12 sm:px-8">
      <main className="mx-auto flex w-full max-w-5xl flex-col gap-10">
        <header className="flex flex-col gap-3">
          <h1 className="text-3xl font-semibold tracking-tight text-foreground sm:text-4xl">
            Video Studio
          </h1>
          <p className="max-w-2xl text-muted-foreground">
            Render an animated video in your browser, or generate every frame
            from scratch with HONEY, our own text-to-video model. No API keys,
            no upload, nothing leaves this device.
          </p>
        </header>

        <Tabs defaultValue="studio" className="gap-8">
          <TabsList>
            <TabsTrigger value="studio">Browser studio</TabsTrigger>
            <TabsTrigger value="honey">HONEY model</TabsTrigger>
          </TabsList>

          <TabsContent value="studio">
            <VideoStudio />
          </TabsContent>

          <TabsContent value="honey">
            <HoneyStudio />
          </TabsContent>
        </Tabs>
      </main>
    </div>
  );
}
