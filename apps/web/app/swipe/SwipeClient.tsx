"use client";

import { AnimatePresence, motion } from "framer-motion";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

type Lean = "asic" | "gpu";

interface Card {
  statement: string;
  lean: Lean;
  weight: number;
  hint: string;
}

const CARDS: Card[] = [
  {
    statement: "My model is a standard transformer (Llama, Mistral, Qwen, Gemma…).",
    lean: "asic",
    weight: 2,
    hint: "Well-trodden architectures are what ASIC compilers support best.",
  },
  {
    statement: "I depend on custom CUDA kernels or unusual ops.",
    lean: "gpu",
    weight: 2,
    hint: "These often don't lower to XLA / Neuron / Gaudi.",
  },
  {
    statement: "I run steady, large-scale training or serving.",
    lean: "asic",
    weight: 1,
    hint: "Scale is where perf-per-watt and pod economics pay off.",
  },
  {
    statement: "My workloads are small, spiky, or experimental.",
    lean: "gpu",
    weight: 1,
    hint: "On-demand GPUs are easier for bursty work.",
  },
  {
    statement: "Cost-per-token or performance-per-watt is my top priority.",
    lean: "asic",
    weight: 2,
    hint: "The classic reason teams move to TPU/Trainium.",
  },
  {
    statement: "I'm doing fast-moving research with frequent architecture changes.",
    lean: "gpu",
    weight: 1,
    hint: "The GPU ecosystem iterates fastest.",
  },
  {
    statement: "I can adopt JAX/XLA or a vendor SDK (Neuron, Gaudi).",
    lean: "asic",
    weight: 1,
    hint: "Toolchain willingness is the real adoption cost.",
  },
  {
    statement: "GPU availability or quota is a genuine constraint for me.",
    lean: "asic",
    weight: 1,
    hint: "ASIC capacity can be easier to get.",
  },
];

export function SwipeClient() {
  const [index, setIndex] = useState(0);
  const [score, setScore] = useState(0);
  const [tally, setTally] = useState({ asic: 0, gpu: 0 });
  const [exitDir, setExitDir] = useState(0);

  const answer = useCallback(
    (yes: boolean) => {
      const card = CARDS[index];
      if (!card) return;
      if (yes) {
        setScore((s) => s + (card.lean === "asic" ? card.weight : -card.weight));
        setTally((t) => ({ ...t, [card.lean]: t[card.lean] + 1 }));
      }
      setExitDir(yes ? 1 : -1);
      setIndex((i) => i + 1);
    },
    [index],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") answer(true);
      if (e.key === "ArrowLeft") answer(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [answer]);

  const done = index >= CARDS.length;

  return (
    <div className="mx-auto max-w-md px-4 py-10 sm:px-6">
      <div className="mb-4 flex items-center justify-between font-mono text-xs text-muted">
        <span>
          {Math.min(index + 1, CARDS.length)} / {CARDS.length}
        </span>
        <span>← no · yes →</span>
      </div>

      <div className="relative h-[320px]">
        <AnimatePresence custom={exitDir}>
          {!done ? (
            <SwipeCard key={index} card={CARDS[index]!} onAnswer={answer} exitDir={exitDir} />
          ) : (
            <Result key="result" score={score} tally={tally} />
          )}
        </AnimatePresence>
      </div>

      {!done && (
        <div className="mt-6 flex justify-center gap-4">
          <button
            type="button"
            onClick={() => answer(false)}
            className="h-12 w-28 rounded-full border border-line-strong font-500 text-muted hover:border-wontfit hover:text-wontfit"
          >
            No
          </button>
          <button
            type="button"
            onClick={() => answer(true)}
            className="h-12 w-28 rounded-full bg-ink font-500 text-white hover:bg-accent-ink"
          >
            Yes
          </button>
        </div>
      )}
    </div>
  );
}

function SwipeCard({
  card,
  onAnswer,
  exitDir,
}: {
  card: Card;
  onAnswer: (yes: boolean) => void;
  exitDir: number;
}) {
  return (
    <motion.div
      className="card absolute inset-0 flex cursor-grab flex-col justify-between p-6 active:cursor-grabbing"
      drag="x"
      dragSnapToOrigin
      dragConstraints={{ left: 0, right: 0 }}
      onDragEnd={(_e, info) => {
        if (info.offset.x > 120) onAnswer(true);
        else if (info.offset.x < -120) onAnswer(false);
      }}
      initial={{ scale: 0.96, opacity: 0, y: 10 }}
      animate={{ scale: 1, opacity: 1, y: 0 }}
      exit={{ x: exitDir * 420, opacity: 0, rotate: exitDir * 12 }}
      transition={{ type: "spring", stiffness: 320, damping: 30 }}
    >
      <span className="eyebrow">decision factor</span>
      <p className="text-2xl font-600 leading-snug tracking-tight">{card.statement}</p>
      <p className="text-sm text-muted">{card.hint}</p>
    </motion.div>
  );
}

function Result({ score, tally }: { score: number; tally: { asic: number; gpu: number } }) {
  const lean =
    score >= 2
      ? {
          title: "ASICs look worth a try",
          tone: "text-runs",
          body: "Your answers point toward an ASIC paying off. Size your actual model next.",
        }
      : score <= -2
        ? {
            title: "Lean GPU for now",
            tone: "text-wontfit",
            body: "Your constraints favor the GPU ecosystem's flexibility.",
          }
        : {
            title: "It's a toss-up",
            tone: "text-tight",
            body: "Reasonable either way — let the numbers decide.",
          };

  return (
    <motion.div
      className="card absolute inset-0 flex flex-col justify-between p-6"
      initial={{ opacity: 0, scale: 0.96 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ type: "spring", stiffness: 300, damping: 28 }}
    >
      <div>
        <span className="eyebrow">result</span>
        <h2 className={`mt-2 text-3xl font-700 tracking-tight ${lean.tone}`}>{lean.title}</h2>
        <p className="mt-3 text-sm leading-relaxed text-muted">{lean.body}</p>
        <div className="mt-4 flex gap-6 font-mono text-sm">
          <span className="text-runs">ASIC-leaning · {tally.asic}</span>
          <span className="text-wontfit">GPU-leaning · {tally.gpu}</span>
        </div>
      </div>
      <Link
        href="/calculator"
        className="rounded-md bg-ink px-5 py-2.5 text-center text-sm font-500 text-white hover:bg-accent-ink"
      >
        Run your model through the calculator
      </Link>
    </motion.div>
  );
}
