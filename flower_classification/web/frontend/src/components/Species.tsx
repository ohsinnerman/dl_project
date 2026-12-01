import { useEffect, useState } from "react";
import { Search } from "lucide-react";
import { api, title, type Info } from "../api";

export function Species({ info }: { info: Info | null }) {
  const [all, setAll] = useState<string[]>([]);
  const [q, setQ] = useState("");
  useEffect(() => {
    api.species().then(setAll).catch(() => setAll([]));
  }, []);
  const taught = info?.taught.map((t) => t.name) ?? [];
  const list = [...all.map((n) => ({ n, taught: false })), ...taught.map((n) => ({ n, taught: true }))]
    .filter(({ n }) => n.includes(q.trim().toLowerCase()))
    .sort((a, b) => a.n.localeCompare(b.n));

  return (
    <div>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="binomial text-[30px] text-moss">Known species</h2>
          <p className="mt-1 text-[15px] text-fern">
            {all.length} from Oxford 102 Flowers{taught.length ? `, plus ${taught.length} you taught` : ""}
          </p>
        </div>
        <label className="relative w-full max-w-xs">
          <span className="sr-only">Filter species</span>
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-fern" />
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Filter by name"
            className="h-10 w-full border border-sage bg-white pl-9 pr-3 text-[14px] focus:border-moss focus:outline-none"
          />
        </label>
      </div>
      <ul className="mt-8 columns-2 gap-10 sm:columns-3 lg:columns-4">
        {list.map(({ n, taught }) => (
          <li key={n} className="break-inside-avoid border-b border-sage/70 py-1.5">
            <span className={`binomial text-[17px] ${taught ? "text-petal" : ""}`}>{title(n)}</span>
            {taught && <span className="ml-2 text-[11px] text-petal">taught</span>}
          </li>
        ))}
      </ul>
      {!list.length && <p className="mt-6 text-fern">No species match “{q}”.</p>}
    </div>
  );
}
