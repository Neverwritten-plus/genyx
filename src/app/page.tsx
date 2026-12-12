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
            Turn a prompt or script into an animated video. Everything renders in
            your browser — no API keys, no upload, nothing leaves this device.
          </p>
        </header>

        <VideoStudio />
      </main>
    </div>
  );
}
