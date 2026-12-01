import { useEffect, useState } from "react";
import { Camera, PenTool, Type } from "lucide-react";
import { api, type Info } from "./api";
import { PhotoMode } from "./components/PhotoMode";
import { WordsMode } from "./components/WordsMode";
import { SketchMode } from "./components/SketchMode";

type Mode = "photo" | "words" | "sketch";

const MODES: { id: Mode; label: string; hint: string; icon: typeof Camera }[] = [
  { id: "photo", label: "Photo", hint: "Identify a product and find look-alikes", icon: Camera },
  { id: "words", label: "Words", hint: "Describe what you want", icon: Type },
  { id: "sketch", label: "Sketch", hint: "Draw its outline", icon: PenTool },
];

export default function App() {
  const [info, setInfo] = useState<Info | null>(null);
  const [offline, setOffline] = useState(false);
  const [mode, setMode] = useState<Mode>(() => (location.hash.slice(1) as Mode) || "photo");

  useEffect(() => {
    api.info().then(setInfo).catch(() => setOffline(true));
  }, []);
  useEffect(() => {
    history.replaceState(null, "", `#${mode}`);
  }, [mode]);

  return (
    <div className="min-h-screen">
      <header className="bg-indigo text-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-end justify-between gap-x-10 gap-y-3 px-5 pb-6 pt-8 sm:px-8">
          <div>
            <h1 className="label-wide text-[clamp(34px,5vw,52px)] leading-none font-extrabold">StyleLens</h1>
            <p className="mt-3 max-w-xl text-[16px] text-white/80">
              Find any fashion product from a photo, a few words or a quick sketch.
            </p>
          </div>
          {info && (
            <p className="label-narrow text-[13px] text-white/65">
              {info.product_types.length} product types, {info.catalogue_size.toLocaleString()} catalogue items
              {info.text_catalogue_size ? `, ${info.text_catalogue_size.toLocaleString()} searchable by words` : ""}
            </p>
          )}
        </div>
      </header>
      <div className="selvedge" aria-hidden />

      <main className="mx-auto max-w-7xl px-5 pb-20 pt-8 sm:px-8">
        {offline && (
          <p className="mb-8 rounded-md border border-selvedge/30 bg-white p-4 text-[15px]">
            The StyleLens server isn't running. Open a terminal in <code>fashion_classification</code> and run{" "}
            <code className="rounded bg-cotton px-1.5 py-0.5">python web/backend/main.py</code>, then reload this page.
          </p>
        )}

        <nav aria-label="Search by" className="mb-8 grid grid-cols-3 gap-2 sm:max-w-2xl">
          {MODES.map(({ id, label, hint, icon: Icon }) => {
            const on = id === mode;
            return (
              <button
                key={id}
                onClick={() => setMode(id)}
                aria-pressed={on}
                className={`group relative rounded-md border px-4 pb-3 pt-3 text-left transition-colors ${
                  on ? "border-indigo bg-white" : "border-seam bg-transparent hover:bg-white"
                }`}
              >
                <span className="flex items-center gap-2">
                  <Icon className={`h-4 w-4 ${on ? "text-selvedge" : "text-thread"}`} />
                  <span className={`label-wide text-[17px] font-semibold ${on ? "text-indigo" : "text-ink"}`}>
                    {label}
                  </span>
                </span>
                <span className="mt-1 hidden text-[12.5px] leading-snug text-thread sm:block">{hint}</span>
                {on && <span className="absolute inset-x-3 -bottom-px h-[3px] rounded-t bg-selvedge" aria-hidden />}
              </button>
            );
          })}
        </nav>

        {mode === "photo" && <PhotoMode similarAvailable={!!info?.features.similar} />}
        {mode === "words" && <WordsMode available={info ? info.features.text : true} />}
        {mode === "sketch" && <SketchMode available={info ? info.features.sketch : true} />}
      </main>

      <footer className="border-t border-seam">
        <div className="mx-auto flex max-w-7xl flex-wrap justify-between gap-3 px-5 py-6 text-[13px] text-thread sm:px-8">
          <span>StyleLens: Fashion Item Classification, Deep Learning and Reinforcement Learning assignment</span>
          {info && (
            <span>
              Classifier {info.model}, words and sketches by fine-tuned CLIP ViT-B/32, running on {info.device}
            </span>
          )}
        </div>
      </footer>
    </div>
  );
}
