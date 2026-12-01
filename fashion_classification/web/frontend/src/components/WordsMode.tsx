import { useState } from "react";
import { LoaderCircle, Search, TriangleAlert } from "lucide-react";
import { api, type Product } from "../api";
import { ProductGrid } from "./ProductGrid";

const IDEAS = [
  "red dress for women",
  "black leather formal shoes for men",
  "blue denim jeans",
  "white sports shoes",
  "gold watch",
  "pink handbag",
  "kurta for ethnic wear",
  "sunglasses",
];

export function WordsMode({ available }: { available: boolean }) {
  const [q, setQ] = useState("");
  const [shown, setShown] = useState<string | null>(null);
  const [results, setResults] = useState<Product[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const search = async (query: string) => {
    const text = query.trim();
    if (!text) return;
    setQ(text);
    setBusy(true);
    setError(null);
    try {
      const r = await api.searchText(text);
      setResults(r.results);
      setShown(text);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  if (!available) return <Unavailable what="Text search" />;

  return (
    <div className="space-y-8">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          search(q);
        }}
        className="flex flex-col gap-3 sm:flex-row"
      >
        <label className="relative flex-1">
          <span className="sr-only">Describe the product</span>
          <Search className="pointer-events-none absolute left-4 top-1/2 h-5 w-5 -translate-y-1/2 text-thread" />
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Describe it: colour, type, who it's for, the occasion"
            className="h-14 w-full rounded-md border border-seam bg-white pl-12 pr-4 text-[17px] placeholder:text-thread/80 focus:border-indigo focus:outline-none"
            autoFocus
          />
        </label>
        <button
          type="submit"
          disabled={busy || !q.trim()}
          className="label-wide flex h-14 items-center justify-center gap-2 rounded-md bg-indigo px-7 text-[15px] font-semibold text-white hover:bg-indigo-deep disabled:opacity-50"
        >
          {busy ? <LoaderCircle className="h-5 w-5 animate-spin" /> : "Search"}
        </button>
      </form>

      <div className="flex flex-wrap gap-2">
        {IDEAS.map((idea) => (
          <button
            key={idea}
            onClick={() => search(idea)}
            className="rounded-full border border-seam bg-white px-3.5 py-1.5 text-[13px] text-ink hover:border-indigo hover:text-indigo"
          >
            {idea}
          </button>
        ))}
      </div>

      {error && (
        <p className="flex items-start gap-2 rounded-md border border-selvedge/30 bg-selvedge/5 p-3 text-[14px] text-selvedge">
          <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0" /> {error}
        </p>
      )}

      {shown && (
        <section>
          <h2 className="mb-5 text-[15px] text-thread">
            Best matches for <span className="font-semibold text-ink">“{shown}”</span>
          </h2>
          <ProductGrid items={results} empty="Nothing matched. Try fewer or different words." />
        </section>
      )}
    </div>
  );
}

export function Unavailable({ what }: { what: string }) {
  return (
    <div className="rounded-md border border-dashed border-seam bg-white p-8 text-[15px] text-thread">
      <p className="font-semibold text-ink">{what} isn't set up yet.</p>
      <p className="mt-2">
        Put <code className="rounded bg-cotton px-1.5 py-0.5 text-ink">clip_index.pt</code> in the{" "}
        <code className="rounded bg-cotton px-1.5 py-0.5 text-ink">checkpoints</code> folder. It's created by{" "}
        <code className="rounded bg-cotton px-1.5 py-0.5 text-ink">python run_all.py --only-clip</code>.
      </p>
    </div>
  );
}
