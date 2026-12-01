import { useCallback, useEffect, useRef, useState } from "react";
import { ImageUp, LoaderCircle, Sprout, TriangleAlert } from "lucide-react";
import { api, pct, title, type Identification } from "../api";

export function Identify({ onTeach, modelName }: { onTeach: (photo: File) => void; modelName?: string }) {
  const [res, setRes] = useState<Identification | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cam, setCam] = useState(false);
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const run = useCallback(async (f: File) => {
    setBusy(true);
    setError(null);
    setFile(f);
    try {
      setRes(await api.identify(f));
      setCam(false);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith("image/"));
      if (f) run(f);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [run]);

  return (
    <div className="grid items-start gap-10 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      <div>
        <button
          type="button"
          onClick={() => input.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            const f = e.dataTransfer.files[0];
            if (f) run(f);
          }}
          aria-label="Upload a flower photo"
          className={`block w-full ${res ? "mounted settle" : ""}`}
        >
          {res ? (
            <span className="relative block aspect-square">
              <img
                src={cam ? res.gradcam : res.input}
                alt="Your flower photo"
                className="h-full w-full object-cover"
              />
              {busy && (
                <span className="absolute inset-0 flex items-center justify-center bg-white/60">
                  <LoaderCircle className="h-8 w-8 animate-spin text-moss" />
                </span>
              )}
            </span>
          ) : (
            <span
              className={`flex aspect-square w-full flex-col items-center justify-center gap-3 rounded-sm border-2 border-dashed px-10 text-center transition-colors ${
                over ? "border-petal bg-white" : "border-sage bg-white/60 hover:bg-white"
              }`}
            >
              {busy ? (
                <LoaderCircle className="h-9 w-9 animate-spin text-moss" />
              ) : (
                <ImageUp className="h-9 w-9 text-moss" strokeWidth={1.4} />
              )}
              <span className="text-[16px]">Drop a flower photo here, or click to choose one</span>
              <span className="text-[13px] text-fern">Close-ups of a single bloom work best. Ctrl+V pastes an image.</span>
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
        {res && (
          <div className="mt-5 flex flex-wrap items-center justify-between gap-3 text-[14px] text-fern">
            <label className="flex cursor-pointer items-center gap-2">
              <input type="checkbox" checked={cam} onChange={(e) => setCam(e.target.checked)} className="accent-petal" />
              Show where the model looked (Grad-CAM)
            </label>
            <span>Click the photo to try another</span>
          </div>
        )}
      </div>

      <div>
        {error && (
          <p className="mb-5 flex items-start gap-2 border border-petal/40 bg-white p-3 text-[14px] text-petal">
            <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0" /> {error}
          </p>
        )}
        {!res && !error && <Intro />}
        {res && <SpecimenLabel r={res} model={modelName} onTeach={() => file && onTeach(file)} />}
      </div>
    </div>
  );
}

function Intro() {
  return (
    <div className="max-w-md pt-2 text-[16px] leading-relaxed text-ink/85">
      <h2 className="binomial text-[30px] leading-tight text-moss">What flower is this?</h2>
      <p className="mt-4">
        FloraLens recognises 102 flower species from the Oxford Flowers collection, from pink primrose to blackberry
        lily.
      </p>
      <p className="mt-3">
        If a photo doesn't match anything it knows, it says so instead of guessing. You can then teach it the new
        species from a few photos, without retraining.
      </p>
    </div>
  );
}

function SpecimenLabel({ r, model, onTeach }: { r: Identification; model?: string; onTeach: () => void }) {
  const today = new Date().toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
  return (
    <article className="specimen-label settle p-6 sm:p-8" aria-live="polite">
      <header className="flex items-baseline justify-between gap-4 border-b border-ink/80 pb-3">
        <span className="text-[13px] tracking-wide text-fern">FloraLens determination</span>
        <span className="text-[13px] text-fern">{today}</span>
      </header>

      {r.unknown ? (
        <div className="py-6">
          <h2 className="binomial text-[clamp(30px,4vw,42px)] leading-tight text-ink">Undetermined</h2>
          <p className="mt-3 text-[15px] leading-relaxed">
            This flower doesn't closely match any species FloraLens knows. Its nearest guess is{" "}
            <span className="binomial text-[17px]">{title(r.label)}</span>, but the match is too weak to trust
            (similarity {r.score.toFixed(2)}, needs {r.threshold?.toFixed(2)}).
          </p>
          <button
            onClick={onTeach}
            className="mt-5 inline-flex items-center gap-2 rounded-sm bg-moss px-4 py-2.5 text-[14px] font-medium text-white hover:bg-moss-deep"
          >
            <Sprout className="h-4 w-4" /> Teach FloraLens this flower
          </button>
        </div>
      ) : (
        <div className="py-6">
          <h2 className="binomial text-[clamp(32px,4.4vw,48px)] leading-[1.05] text-moss">{title(r.label)}</h2>
          <p className="mt-3 text-[15px]">
            <span className="font-semibold tabular-nums">{pct(r.p)}</span> confidence
            {r.taught && <span className="ml-2 text-petal">(a species you taught)</span>}
          </p>
        </div>
      )}

      <section className="border-t border-sage pt-4">
        <h3 className="text-[13px] text-fern">Also considered</h3>
        <ol className="mt-2 divide-y divide-sage/70">
          {r.top.map((t, i) => (
            <li key={t.label} className="flex items-center gap-3 py-2 text-[15px]">
              <span className="w-5 text-[12px] text-fern tabular-nums">{i + 1}</span>
              <span className={`binomial flex-1 text-[17px] ${i === 0 ? "text-ink" : "text-ink/75"}`}>
                {title(t.label)}
                {t.taught && <span className="ml-2 font-sans text-[12px] not-italic text-petal">taught</span>}
              </span>
              <span className="h-1.5 w-24 overflow-hidden rounded-full bg-sage/60">
                <span className="block h-full bg-moss" style={{ width: `${Math.max(3, t.p * 100)}%` }} />
              </span>
              <span className="w-11 text-right text-[13px] text-fern tabular-nums">{pct(t.p)}</span>
            </li>
          ))}
        </ol>
      </section>
      <footer className="mt-4 border-t border-ink/80 pt-3 text-[12.5px] text-fern">
        Determined by {model ?? "the model"}, calibrated confidence, open-set check at 95% recall
      </footer>
    </article>
  );
}
