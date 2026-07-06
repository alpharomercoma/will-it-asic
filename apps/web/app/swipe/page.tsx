import type { Metadata } from "next";
import { SwipeClient } from "./SwipeClient";

export const metadata: Metadata = {
  title: "Should you use ASICs? · will-it-asic",
  description: "Swipe through the trade-offs to see whether an AI ASIC fits your situation.",
};

export default function SwipePage() {
  return (
    <div>
      <header className="border-b border-line">
        <div className="mx-auto max-w-md px-4 py-8 text-center sm:px-6">
          <span className="eyebrow">should you?</span>
          <h1 className="mt-2 text-3xl font-700 tracking-tight">Should you use ASICs?</h1>
          <p className="mt-2 text-sm text-muted">
            Swipe right for yes, left for no. Eight quick trade-offs, one recommendation.
          </p>
        </div>
      </header>
      <SwipeClient />
    </div>
  );
}
