import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = {
  title: "How ASICs work vs GPUs — will-it-asic",
  description:
    "Systolic arrays vs SIMT, the memory wall, and the compiler gate: what actually decides whether a model runs on a TPU, Trainium, or Gaudi.",
};

function Eyebrow({ children }: { children: React.ReactNode }) {
  return <div className="eyebrow mb-2">{children}</div>;
}

function Source({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noreferrer" className="text-accent hover:underline">
      {children}
    </a>
  );
}

export default function ExplainerPage() {
  return (
    <div>
      <header className="border-b border-line">
        <div className="mx-auto max-w-3xl px-4 py-12 sm:px-6">
          <span className="eyebrow">how it works</span>
          <h1 className="mt-3 text-4xl font-700 leading-tight tracking-tight">
            ASICs vs GPUs, without the marketing
          </h1>
          <p className="mt-4 text-lg leading-relaxed text-muted">
            A GPU is a general parallel computer that happens to be great at matrix math. An AI ASIC
            — a TPU, Trainium, or Gaudi — is silicon built for almost nothing <em>but</em> matrix
            math. That difference decides what runs, how fast, and at what cost.
          </p>
        </div>
      </header>

      <article className="mx-auto max-w-3xl space-y-14 px-4 py-14 sm:px-6">
        <section>
          <Eyebrow>the chip</Eyebrow>
          <h2 className="text-2xl font-600 tracking-tight">
            Systolic arrays vs thousands of cores
          </h2>
          <p className="mt-3 leading-relaxed text-muted">
            A GPU spreads work across thousands of small cores (NVIDIA calls them CUDA cores,
            grouped into streaming multiprocessors) plus dedicated Tensor Cores. It's flexible: any
            operation you can express in CUDA runs.
          </p>
          <p className="mt-3 leading-relaxed text-muted">
            A TPU instead pours most of its transistors into a{" "}
            <strong className="text-ink">matrix multiply unit</strong> — a systolic array, a grid of
            multiply-accumulate cells that streams data through in lockstep. It does one thing,
            enormously well, and skips the general-purpose machinery a GPU spends area on.
            Trainium's NeuronCores and Gaudi's MME engines follow the same idea (
            <Source href="https://cloud.google.com/blog/products/ai-machine-learning/an-in-depth-look-at-googles-first-tensor-processing-unit-tpu">
              Google's first-TPU write-up
            </Source>{" "}
            is still the clearest explanation).
          </p>

          <div className="card mt-6 grid gap-px overflow-hidden bg-line sm:grid-cols-2">
            <div className="bg-surface p-5">
              <div className="font-mono text-sm font-600">GPU · SIMT</div>
              <p className="mt-2 text-sm leading-relaxed text-muted">
                Thousands of cores + Tensor Cores. Runs arbitrary kernels. The whole CUDA ecosystem
                works out of the box. You pay area and power for that generality.
              </p>
            </div>
            <div className="bg-surface p-5">
              <div className="font-mono text-sm font-600">ASIC · systolic array</div>
              <p className="mt-2 text-sm leading-relaxed text-muted">
                A giant MXU/MME with little else. Unmatched throughput-per-watt on the ops it
                supports — but only the ops the compiler knows how to lower.
              </p>
            </div>
          </div>
        </section>

        <section>
          <Eyebrow>the bottleneck</Eyebrow>
          <h2 className="text-2xl font-600 tracking-tight">It's usually memory, not math</h2>
          <p className="mt-3 leading-relaxed text-muted">
            For large-model inference, the limiter is rarely peak FLOPS — it's whether the weights
            and the <strong className="text-ink">KV cache</strong> fit in high-bandwidth memory, and
            how fast that memory can be read. A 70B model in bf16 is ~140&nbsp;GB of weights before
            you serve a single token; the KV cache then grows with batch size and context length.
          </p>
          <p className="mt-3 leading-relaxed text-muted">
            This is why HBM capacity and bandwidth headline every accelerator's spec sheet, and why
            the calculator leads with a per-chip occupancy meter rather than a TFLOPS number.
            Training adds gradients and optimizer state on top — mixed-precision Adam needs roughly{" "}
            <span className="font-mono text-ink">18 bytes per parameter</span>, so a 70B model wants
            ~1.3&nbsp;TB before activations.
          </p>
        </section>

        <section>
          <Eyebrow>the gate</Eyebrow>
          <h2 className="text-2xl font-600 tracking-tight">The compiler decides what runs</h2>
          <p className="mt-3 leading-relaxed text-muted">
            Here is the part GPU calculators miss. On a GPU, if a model fits, it almost certainly
            runs — CUDA covers the ecosystem. On an ASIC, your model must be lowered by a vendor
            compiler: <strong className="text-ink">XLA</strong> for TPU,{" "}
            <strong className="text-ink">AWS Neuron</strong> for Trainium/Inferentia, and the{" "}
            <strong className="text-ink">Intel Gaudi software suite</strong> for Gaudi. A custom
            CUDA kernel, an unusual attention variant, or a brand-new architecture can fit perfectly
            in memory and still fail to compile.
          </p>
          <p className="mt-3 leading-relaxed text-muted">
            That's why a verdict here is never memory alone. We combine the memory fit with a
            compiler-support signal, and — for popular models — curated, cited notes confirming a
            model actually runs. When we can't confirm it, we say{" "}
            <span className="font-mono">UNKNOWN</span> rather than guess.
          </p>
        </section>

        <section>
          <Eyebrow>training vs inference</Eyebrow>
          <h2 className="text-2xl font-600 tracking-tight">Two very different questions</h2>
          <div className="mt-4 space-y-3 text-sm leading-relaxed text-muted">
            <p>
              <strong className="text-ink">Inference</strong> needs weights + KV cache. It shards
              cleanly across chips with tensor and pipeline parallelism, and inference-tuned parts
              (Inferentia, TPU v5e, the upcoming inference TPUs) optimize for memory bandwidth and
              latency.
            </p>
            <p>
              <strong className="text-ink">Training</strong> also stores gradients and optimizer
              state, and keeps activations for the backward pass. ZeRO/FSDP shard the model state
              across chips; activation checkpointing trades compute to shrink the activation
              footprint. The calculator models all of this — toggle the workload to watch the memory
              change.
            </p>
          </div>
        </section>

        <section>
          <Eyebrow>the trade</Eyebrow>
          <h2 className="text-2xl font-600 tracking-tight">When an ASIC is worth it</h2>
          <div className="mt-4 grid gap-px overflow-hidden rounded-card bg-line sm:grid-cols-2">
            <div className="bg-surface p-5">
              <div className="font-mono text-sm font-600 text-runs">leans yes</div>
              <ul className="mt-2 space-y-1.5 text-sm text-muted">
                <li>· Standard transformer architectures</li>
                <li>· Steady, large-scale training or serving</li>
                <li>· Cost-per-token or perf-per-watt matters most</li>
                <li>· You can adopt JAX/XLA or the vendor SDK</li>
                <li>· GPU supply is the constraint</li>
              </ul>
            </div>
            <div className="bg-surface p-5">
              <div className="font-mono text-sm font-600 text-wontfit">leans no</div>
              <ul className="mt-2 space-y-1.5 text-sm text-muted">
                <li>· Custom CUDA kernels or exotic ops</li>
                <li>· Fast-moving research, frequent arch changes</li>
                <li>· Small / bursty workloads</li>
                <li>· A tiny team on a tight deadline</li>
                <li>· You need the broadest tooling ecosystem</li>
              </ul>
            </div>
          </div>
          <p className="mt-6 leading-relaxed text-muted">
            Not sure where you land?{" "}
            <Link href="/swipe" className="text-accent hover:underline">
              Swipe through the trade-offs
            </Link>{" "}
            or{" "}
            <Link href="/calculator" className="text-accent hover:underline">
              run your model through the calculator
            </Link>
            .
          </p>
        </section>
      </article>
    </div>
  );
}
