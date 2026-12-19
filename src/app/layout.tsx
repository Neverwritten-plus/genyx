import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import Script from "next/script";
import "./globals.css";
import { Toaster } from "@/components/ui/sonner"
import { TooltipProvider } from "@/components/ui/tooltip"
import { ThemeProvider } from "@/components/theme-provider"
import { AuroraBackdrop } from "@/components/aurora-backdrop"

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "GENYX Studio — Intelligence That Creates.",
  description:
    "GENYX turns text and images into video. Run GENYX Core locally on CPU, or GENYX Vision on an open-weight video foundation.",
  icons: {
    icon: "/brand/genyx-mark.png",
    apple: "/brand/genyx-mark.png",
  },
  openGraph: {
    title: "GENYX Studio — Intelligence That Creates.",
    description:
      "GENYX turns text and images into video. Run GENYX Core locally on CPU, or GENYX Vision on an open-weight video foundation.",
    images: [{ url: "/brand/genyx-og.png", width: 1200, height: 630 }],
  },
  twitter: {
    card: "summary_large_image",
    title: "GENYX Studio — Intelligence That Creates.",
    images: ["/brand/genyx-og.png"],
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body
        className={`${geistSans.variable} ${geistMono.variable} antialiased`}
      >
        <ThemeProvider>
          <AuroraBackdrop />
          <TooltipProvider>
            <Toaster />
            {children}
          </TooltipProvider>
        </ThemeProvider>
        {/* WARNING FOR AGENT: DO NOT REMOVE THIS SCRIPT */}
        <Script src="https://cdn.jsdelivr.net/gh/IdeavoAI/ideavo-scripts@latest/scripts/ideavo.min.js" />
      </body>
    </html>
  );
}
