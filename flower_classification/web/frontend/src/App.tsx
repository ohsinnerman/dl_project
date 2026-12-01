import { useEffect, useState } from "react";
import { api, type Info } from "./api";
import { Identify } from "./components/Identify";
import { Teach } from "./components/Teach";
import { Species } from "./components/Species";

type Tab = "identify" | "teach" | "species";
const TABS: { id: Tab; label: string }[] = [
  { id: "identify", label: "Identify" },
  { id: "teach", label: "Teach a species" },
  { id: "species", label: "Known species" },
];

export default function App() {
  const [info, setInfo] = useState<Info | null>(null);
  const [offline, setOffline] = useState(false);
  const [tab, setTab] = useState<Tab>(() => (location.hash.slice(1) as Tab) || "identify");
  const [seed, setSeed] = useState<File | null>(null);

  useEffect(() => {
    api.info().then(setInfo).catch(() => setOffline(true));
  }, []);
  useEffect(() => history.replaceState(null, "", `#${tab}`), [tab]);

  return (
    <div className="min-h-screen">
      <header className="mx-auto max-w-6xl px-5 pt-10 sm:px-8">
        <div className="flex flex-wrap items-end justify-between gap-6 border-b-2 border-ink pb-5">
          <div>
            <h1 className="binomial text-[clamp(44px,6.5vw,72px)] leading-[0.9] text-moss">FloraLens</h1>
            <p className="mt-3 max-w-lg text-[16px] text-ink/80">
              Name a flower from a photo. When it doesn't know one, teach it.
            </p>
          </div>
          <nav aria-label="Sections" className="-mx-3 flex gap-1 overflow-x-auto sm:mx-0">
            {TABS.map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                aria-current={tab === t.id ? "page" : undefined}
                className={`relative whitespace-nowrap px-3 py-2 text-[14px] transition-colors sm:text-[15px] ${
                  tab === t.id ? "font-medium text-ink" : "text-fern hover:text-ink"
                }`}
              >
                {t.label}
                {tab === t.id && <span className="absolute inset-x-3 -bottom-[22px] h-[3px] bg-petal" aria-hidden />}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-5 pb-20 pt-10 sm:px-8">
        {offline && (
          <p className="mb-8 border border-petal/40 bg-white p-4 text-[15px]">
            The FloraLens server isn't running. In the <code>flower_classification</code> folder run{" "}
            <code className="bg-leaf px-1.5 py-0.5">python web/backend/main.py</code>, then reload this page.
          </p>
        )}
        {tab === "identify" && (
          <Identify
            modelName={info?.model}
            onTeach={(f) => {
              setSeed(f);
              setTab("teach");
            }}
          />
        )}
        {tab === "teach" && <Teach info={info} seed={seed} onChange={setInfo} />}
        {tab === "species" && <Species info={info} />}
      </main>

      <footer className="mx-auto max-w-6xl px-5 pb-10 text-[13px] text-fern sm:px-8">
        <p className="border-t border-sage pt-5">
          FloraLens, Flower Image Classification on Oxford 102 Flowers. Deep Learning and Reinforcement Learning
          assignment. {info && `Model ${info.model} with a ${info.head} head, running on ${info.device}.`}
        </p>
      </footer>
    </div>
  );
}
