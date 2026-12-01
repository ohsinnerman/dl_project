import { useCallback, useEffect, useRef, useState } from "react";
import { ImageUp, LoaderCircle, TriangleAlert } from "lucide-react";
import { api, pct, swatch, type Analysis, type Product } from "../api";
import { ProductGrid } from "./ProductGrid";

export function PhotoMode({ similarAvailable }: { similarAvailable: boolean }) {
  const [result, setResult] = useState<Analysis | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [examples, setExamples] = useState<Product[]>([]);
  const [showCam, setShowCam] = useState(false);
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.examples().then(setExamples).catch(() => setExamples([]));
  }, []);

  const run = useCallback(async (file: Blob) => {
    setBusy(true);
    setError(null);
    try {
      setResult(await api.analyze(file));
      setShowCam(false);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, []);

  // paste an image from the clipboard
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith("image/"));
      if (f) run(f);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [run]);

  const tryExample = async (p: Product) => run(await (await fetch(p.thumb)).blob());

  return (
    <div className="space-y-10">
      <div className="grid gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        {/* drop zone / preview */}
        <div>
          <button
            type="button"
            onClick={() => input.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              const f = e.dataTransfer.files[0];
              if (f) run(f);
            }}
            className={`relative flex aspect-square w-full items-center justify-center overflow-hidden rounded-md border-2 border-dashed bg-white transition-colors ${
              dragging ? "border-selvedge bg-selvedge/5" : "border-seam hover:border-indigo/50"
            }`}
            aria-label="Upload a product photo"
          >
            {result ? (
              <img
                src={showCam && result.gradcam ? result.gradcam : result.input}
                alt="Your photo"
                className="h-full w-full object-contain"
              />
            ) : (
              <span className="flex flex-col items-center gap-3 px-8 text-center text-thread">
                <ImageUp className="h-9 w-9 text-indigo" strokeWidth={1.5} />
                <span className="text-[15px] text-ink">Drop a product photo here, or click to choose one</span>
                <span className="text-[13px]">You can also paste an image with Ctrl+V</span>
              </span>
            )}
            {busy && (
              <span className="absolute inset-0 flex items-center justify-center bg-white/70">
                <LoaderCircle className="h-8 w-8 animate-spin text-indigo" />
              </span>
            )}
          </button>
          <input
            ref={input}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => e.target.files?.[0] && run(e.target.files[0])}
          />
          {result && <p className="mt-2 text-[13px] text-thread">Click or drop another photo to analyse it.</p>}
          {result?.gradcam && (
            <label className="mt-2 flex cursor-pointer items-center gap-2 text-[13px] text-thread">
              <input
                type="checkbox"
                checked={showCam}
                onChange={(e) => setShowCam(e.target.checked)}
                className="accent-selvedge"
              />
              Show what the model looked at (Grad-CAM)
            </label>
          )}
        </div>

        {/* analysis */}
        <div className="min-w-0">
          {error && (
            <p className="mb-4 flex items-start gap-2 rounded-md border border-selvedge/30 bg-selvedge/5 p-3 text-[14px] text-selvedge">
              <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0" /> {error}
            </p>
          )}
          {!result && !error && (
            <div>
              <h2 className="label-wide text-[22px] font-semibold text-indigo">Or try a catalogue item</h2>
              <p className="mt-1 text-[14px] text-thread">Click one to analyse it.</p>
              <div className="mt-4 grid grid-cols-4 gap-3">
                {examples.map((p) => (
                  <button
                    key={p.index}
                    onClick={() => tryExample(p)}
                    className="aspect-[3/4] overflow-hidden rounded-md border border-seam bg-white p-1.5 hover:border-indigo"
                    title={p.name}
                  >
                    <img src={p.thumb} alt={p.name} className="h-full w-full object-contain" />
                  </button>
                ))}
              </div>
            </div>
          )}
          {result && <AnalysisPanel r={result} />}
        </div>
      </div>

      {result && similarAvailable && (
        <section>
          <h2 className="label-wide mb-5 text-[22px] font-semibold text-indigo">Looks like this</h2>
          <ProductGrid items={result.similar} empty="No similar products in the catalogue." />
        </section>
      )}
    </div>
  );
}

function AnalysisPanel({ r }: { r: Analysis }) {
  return (
    <div className="reveal">
      {r.unsure && (
        <p className="mb-4 rounded-md border border-chalk bg-chalk/25 p-3 text-[14px] text-ink">
          This doesn't look like any product type StyleLens knows well. The closest match is shown below, but treat it
          as a guess.
        </p>
      )}
      <p className="text-[14px] text-thread">Product type</p>
      <h2 className="label-wide mt-1 text-[clamp(30px,4.2vw,46px)] leading-[1.05] font-bold text-indigo">
        {r.type.label}
      </h2>
      <p className="mt-2 text-[15px] text-ink">
        <span className="font-semibold tabular-nums">{pct(r.type.p)}</span> confident
      </p>

      <dl className="mt-6 grid grid-cols-2 gap-x-6 gap-y-4 border-y border-seam py-5 sm:grid-cols-4">
        {r.tags.map((t) => (
          <div key={t.task}>
            <dt className="text-[12px] text-thread">{t.task}</dt>
            <dd className="mt-1 flex items-center gap-2 text-[15px] font-medium">
              {t.task === "Colour" && (
                <span
                  className="h-4 w-4 rounded-full border border-black/15"
                  style={{ background: swatch(t.label) }}
                  aria-hidden
                />
              )}
              {t.label}
            </dd>
            <dd className="text-[12px] text-thread tabular-nums">{pct(t.p)}</dd>
          </div>
        ))}
      </dl>

      <h3 className="mt-6 text-[14px] font-semibold">Top 5 guesses</h3>
      <ol className="mt-3 space-y-2">
        {r.type.top.map((t, i) => (
          <li key={t.label} className="grid grid-cols-[minmax(0,10rem)_1fr_3rem] items-center gap-3 text-[14px]">
            <span className={`truncate ${i === 0 ? "font-semibold" : ""}`}>{t.label}</span>
            <span className="h-2 overflow-hidden rounded-full bg-seam/60">
              <span
                className={`block h-full rounded-full ${i === 0 ? "bg-indigo" : "bg-thread/60"}`}
                style={{ width: `${Math.max(2, t.p * 100)}%` }}
              />
            </span>
            <span className="text-right text-thread tabular-nums">{pct(t.p)}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}
