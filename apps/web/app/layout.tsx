import type { Metadata } from "next";
import { IBM_Plex_Mono, IBM_Plex_Sans } from "next/font/google";
import Link from "next/link";
import type { ReactNode } from "react";
import "./globals.css";

const sans = IBM_Plex_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-plex-sans",
  display: "swap",
});

const mono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-plex-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "will-it-asic · can your model run on a TPU, Trainium, or Gaudi?",
  description:
    "Vendor-neutral calculator and reference for AI ASICs. Memory fit plus compiler compatibility, for training and inference, with a source for every spec.",
};

const NAV = [
  { href: "/calculator", label: "Calculator" },
  { href: "/compare", label: "Compare" },
  { href: "/explainer", label: "How it works" },
  { href: "/swipe", label: "Should I?" },
];

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`}>
      <body className="min-h-dvh flex flex-col">
        <header className="sticky top-0 z-40 border-b border-line bg-paper/85 backdrop-blur">
          <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-4 sm:px-6">
            <Link href="/" className="flex items-center gap-2 font-mono text-sm font-600">
              <span aria-hidden className="inline-block h-3 w-3 rounded-[2px] bg-accent" />
              <span className="tracking-tight">will-it-asic</span>
            </Link>
            <nav className="flex items-center gap-1 text-sm">
              {NAV.map((item) => (
                <Link
                  key={item.href}
                  href={item.href}
                  className="rounded-md px-2.5 py-1.5 text-muted transition-colors hover:bg-line/60 hover:text-ink"
                >
                  {item.label}
                </Link>
              ))}
            </nav>
          </div>
        </header>

        <main className="flex-1">{children}</main>

        <footer className="mt-20 border-t border-line">
          <div className="mx-auto max-w-6xl px-4 py-10 text-sm text-muted sm:px-6">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
              <div className="max-w-md">
                <div className="font-mono text-ink">will-it-asic</div>
                <p className="mt-2 leading-relaxed">
                  Vendor-neutral and open source. Every hardware figure links to a primary source.
                  Results are first-order estimates, so validate against a real run.
                </p>
              </div>
              <div className="font-mono text-xs leading-relaxed text-muted">
                <div>TPU · Trainium · Gaudi · GPU</div>
                <div>training &amp; inference</div>
                <div>MIT licensed</div>
              </div>
            </div>
          </div>
        </footer>
      </body>
    </html>
  );
}
