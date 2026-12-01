import { pct, swatch, type Product } from "../api";

export function ProductCard({ p, rank }: { p: Product; rank: number }) {
  return (
    <figure className="reveal group flex flex-col" style={{ animationDelay: `${Math.min(rank, 12) * 30}ms` }}>
      <div className="relative aspect-[3/4] overflow-hidden rounded-t-md border border-b-0 border-seam bg-white">
        <img
          src={p.thumb}
          alt={p.name}
          loading="lazy"
          className="h-full w-full object-contain p-2 transition-transform duration-300 group-hover:scale-[1.03]"
        />
      </div>
      {/* hang tag */}
      <figcaption className="relative rounded-b-md border border-seam bg-white px-3 pb-3 pt-4">
        <span className="tag-hole absolute -top-[5px] left-1/2 -translate-x-1/2" aria-hidden />
        <p className="line-clamp-2 min-h-[2.5em] text-[13px] leading-[1.25] font-medium text-ink">{p.name}</p>
        <div className="mt-2 flex items-center justify-between gap-2 text-[12px] text-thread">
          <span className="flex min-w-0 items-center gap-1.5">
            <span
              className="h-3 w-3 shrink-0 rounded-full border border-black/15"
              style={{ background: swatch(p.colour) }}
              aria-hidden
            />
            <span className="truncate">{p.type}</span>
          </span>
          <span className="label-narrow shrink-0 tabular-nums" title="Similarity to your query">
            {pct(Math.max(0, p.score))} match
          </span>
        </div>
      </figcaption>
    </figure>
  );
}

export function ProductGrid({ items, empty }: { items: Product[]; empty?: string }) {
  if (!items.length)
    return empty ? <p className="py-10 text-center text-thread">{empty}</p> : null;
  return (
    <div className="grid grid-cols-2 gap-x-4 gap-y-6 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-6">
      {items.map((p, i) => (
        <ProductCard key={`${p.source}-${p.index}`} p={p} rank={i} />
      ))}
    </div>
  );
}
