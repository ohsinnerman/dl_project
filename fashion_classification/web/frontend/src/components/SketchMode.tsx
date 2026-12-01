import { useCallback, useEffect, useRef, useState } from "react";
import { Eraser, LoaderCircle, PenLine, RotateCcw, Trash2, TriangleAlert } from "lucide-react";
import { api, type Product } from "../api";
import { ProductGrid } from "./ProductGrid";
import { Unavailable } from "./WordsMode";

const SIZE = 480; // internal canvas resolution
type Stroke = { pts: [number, number][]; width: number; erase: boolean };

export function SketchMode({ available }: { available: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const strokes = useRef<Stroke[]>([]);
  const current = useRef<Stroke | null>(null);
  const [tool, setTool] = useState<"pen" | "eraser">("pen");
  const [width, setWidth] = useState(6);
  const [count, setCount] = useState(0);
  const [results, setResults] = useState<Product[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number | undefined>(undefined);

  const redraw = useCallback(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, SIZE, SIZE);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const s of [...strokes.current, ...(current.current ? [current.current] : [])]) {
      ctx.globalCompositeOperation = s.erase ? "destination-out" : "source-over";
      ctx.strokeStyle = "#1a1c26";
      ctx.lineWidth = s.erase ? s.width * 4 : s.width;
      ctx.beginPath();
      s.pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      if (s.pts.length === 1) ctx.lineTo(s.pts[0][0] + 0.1, s.pts[0][1]);
      ctx.stroke();
    }
    ctx.globalCompositeOperation = "source-over";
  }, []);

  const search = useCallback(async () => {
    const c = canvas.current;
    if (!c || !strokes.current.some((s) => !s.erase)) return;
    setBusy(true);
    setError(null);
    try {
      const blob = await new Promise<Blob>((res) => c.toBlob((b) => res(b!), "image/png"));
      setResults((await api.searchSketch(blob)).results);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, []);

  const scheduleSearch = () => {
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(search, 450);
  };

  const point = (e: React.PointerEvent): [number, number] => {
    const r = canvas.current!.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * SIZE, ((e.clientY - r.top) / r.height) * SIZE];
  };

  useEffect(() => () => window.clearTimeout(timer.current), []);

  if (!available) return <Unavailable what="Sketch search" />;

  const undo = () => {
    strokes.current.pop();
    setCount(strokes.current.length);
    redraw();
    if (strokes.current.length) scheduleSearch();
    else setResults([]);
  };
  const clear = () => {
    strokes.current = [];
    setCount(0);
    setResults([]);
    redraw();
  };

  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      <div>
        <div className="relative">
          <canvas
            ref={canvas}
            width={SIZE}
            height={SIZE}
            className="pattern-paper aspect-square w-full touch-none rounded-md border-2 border-indigo/70 bg-white"
            style={{ cursor: "crosshair" }}
            aria-label="Drawing area. Draw the outline of a product."
            onPointerDown={(e) => {
              (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId);
              current.current = { pts: [point(e)], width, erase: tool === "eraser" };
              redraw();
            }}
            onPointerMove={(e) => {
              if (!current.current) return;
              current.current.pts.push(point(e));
              redraw();
            }}
            onPointerUp={() => {
              if (!current.current) return;
              strokes.current.push(current.current);
              current.current = null;
              setCount(strokes.current.length);
              redraw();
              scheduleSearch();
            }}
          />
          {count === 0 && (
            <p className="pointer-events-none absolute inset-0 flex items-center justify-center px-10 text-center text-[15px] text-thread">
              Draw the outline of a shoe, a bag, a dress, a watch… Results update as you draw.
            </p>
          )}
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <ToolButton active={tool === "pen"} onClick={() => setTool("pen")} label="Pen">
            <PenLine className="h-4 w-4" />
          </ToolButton>
          <ToolButton active={tool === "eraser"} onClick={() => setTool("eraser")} label="Eraser">
            <Eraser className="h-4 w-4" />
          </ToolButton>
          <label className="ml-1 flex items-center gap-2 text-[13px] text-thread">
            Line
            <input
              type="range"
              min={3}
              max={14}
              value={width}
              onChange={(e) => setWidth(+e.target.value)}
              className="w-24 accent-indigo"
            />
          </label>
          <span className="flex-1" />
          <ToolButton onClick={undo} label="Undo" disabled={!count}>
            <RotateCcw className="h-4 w-4" />
          </ToolButton>
          <ToolButton onClick={clear} label="Clear" disabled={!count}>
            <Trash2 className="h-4 w-4" />
          </ToolButton>
        </div>
      </div>

      <div className="min-w-0">
        <div className="mb-5 flex items-center gap-3">
          <h2 className="label-wide text-[22px] font-semibold text-indigo">
            {count ? "Products shaped like your sketch" : "Your matches will appear here"}
          </h2>
          {busy && <LoaderCircle className="h-5 w-5 animate-spin text-indigo" />}
        </div>
        {error && (
          <p className="mb-4 flex items-start gap-2 rounded-md border border-selvedge/30 bg-selvedge/5 p-3 text-[14px] text-selvedge">
            <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0" /> {error}
          </p>
        )}
        <div className="[&>div]:xl:grid-cols-4">
          <ProductGrid items={results.slice(0, 12)} />
        </div>
      </div>
    </div>
  );
}

function ToolButton(props: {
  active?: boolean;
  onClick: () => void;
  label: string;
  disabled?: boolean;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={props.onClick}
      disabled={props.disabled}
      className={`flex h-9 items-center gap-1.5 rounded-md border px-3 text-[13px] disabled:opacity-40 ${
        props.active ? "border-indigo bg-indigo text-white" : "border-seam bg-white text-ink hover:border-indigo"
      }`}
    >
      {props.children}
      {props.label}
    </button>
  );
}
