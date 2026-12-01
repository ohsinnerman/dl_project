import { useEffect, useMemo, useRef, useState } from "react";
import { Check, ImagePlus, LoaderCircle, TriangleAlert, X } from "lucide-react";
import { api, title, type Info } from "../api";

export function Teach({
  info,
  seed,
  onChange,
}: {
  info: Info | null;
  seed: File | null;
  onChange: (i: Info) => void;
}) {
  const [name, setName] = useState("");
  const [files, setFiles] = useState<File[]>(seed ? [seed] : []);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (seed) setFiles((f) => (f.includes(seed) ? f : [seed, ...f]));
  }, [seed]);

  const previews = useMemo(() => files.map((f) => URL.createObjectURL(f)), [files]);
  useEffect(() => () => previews.forEach(URL.revokeObjectURL), [previews]);

  const add = (list: FileList | null) => {
    if (!list) return;
    const imgs = [...list].filter((f) => f.type.startsWith("image/"));
    setFiles((f) => [...f, ...imgs].slice(0, 20));
  };

  const submit = async () => {
    setBusy(true);
    setMsg(null);
    try {
      const r = await api.teach(name, files);
      onChange(r);
      setMsg({ ok: true, text: `Learned ${title(r.name)} from ${r.photos} photo${r.photos > 1 ? "s" : ""}. Try it in Identify.` });
      setName("");
      setFiles([]);
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };

  const forget = async (n?: string) => {
    try {
      onChange(await api.forget(n));
      setMsg({ ok: true, text: n ? `Forgot ${title(n)}.` : "Forgot all taught species." });
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    }
  };

  if (info && !info.can_teach)
    return (
      <p className="max-w-xl text-[15px] text-fern">
        Teaching needs a model trained with a cosine classifier head. Retrain with <code>--head cosine</code>.
      </p>
    );

  return (
    <div className="grid gap-12 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
        className="space-y-6"
      >
        <div>
          <h2 className="binomial text-[30px] text-moss">Teach a new species</h2>
          <p className="mt-2 max-w-lg text-[15px] leading-relaxed text-ink/85">
            Add three to ten photos of one kind of flower and give it a name. FloraLens averages what it sees in them
            into a new reference point. It takes about a second and needs no retraining.
          </p>
        </div>

        <label className="block">
          <span className="block text-[14px] font-medium">Species name</span>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g. jasmine, marigold, ixora"
            className="binomial mt-2 h-12 w-full max-w-md border-b-2 border-ink/70 bg-transparent px-1 text-[22px] placeholder:font-sans placeholder:text-[15px] placeholder:not-italic placeholder:text-fern focus:border-petal focus:outline-none"
          />
        </label>

        <div>
          <span className="text-[14px] font-medium">Photos ({files.length}/20)</span>
          <div
            className="mt-2 grid grid-cols-3 gap-3 sm:grid-cols-5"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              add(e.dataTransfer.files);
            }}
          >
            {previews.map((src, i) => (
              <div key={src} className="group relative aspect-square bg-white p-1.5 shadow-[0_1px_0_#d4ded6]">
                <img src={src} alt={`Photo ${i + 1}`} className="h-full w-full object-cover" />
                <button
                  type="button"
                  onClick={() => setFiles((f) => f.filter((_, j) => j !== i))}
                  className="absolute right-0.5 top-0.5 rounded-full bg-ink/75 p-1 text-white opacity-0 group-hover:opacity-100 focus:opacity-100"
                  aria-label={`Remove photo ${i + 1}`}
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
            {files.length < 20 && (
              <button
                type="button"
                onClick={() => input.current?.click()}
                className="flex aspect-square flex-col items-center justify-center gap-1 border-2 border-dashed border-sage bg-white/60 text-[12px] text-fern hover:border-moss hover:text-moss"
              >
                <ImagePlus className="h-6 w-6" strokeWidth={1.5} />
                Add photos
              </button>
            )}
          </div>
          <input ref={input} type="file" accept="image/*" multiple className="hidden" onChange={(e) => add(e.target.files)} />
        </div>

        <button
          type="submit"
          disabled={busy || !name.trim() || !files.length}
          className="inline-flex h-11 items-center gap-2 rounded-sm bg-moss px-5 text-[15px] font-medium text-white hover:bg-moss-deep disabled:opacity-45"
        >
          {busy && <LoaderCircle className="h-4 w-4 animate-spin" />} Teach this species
        </button>

        {msg && (
          <p
            className={`flex items-start gap-2 text-[14px] ${msg.ok ? "text-moss" : "text-petal"}`}
            role="status"
          >
            {msg.ok ? <Check className="mt-0.5 h-4 w-4" /> : <TriangleAlert className="mt-0.5 h-4 w-4" />} {msg.text}
          </p>
        )}
      </form>

      <aside className="specimen-label h-fit p-6">
        <h3 className="border-b border-ink/80 pb-2 text-[14px] font-medium">Species you've taught</h3>
        {info?.taught.length ? (
          <>
            <ul className="divide-y divide-sage/70">
              {info.taught.map((t) => (
                <li key={t.name} className="flex items-center gap-3 py-2.5">
                  <span className="binomial flex-1 text-[18px]">{title(t.name)}</span>
                  <span className="text-[12px] text-fern">{t.photos} photos</span>
                  <button
                    onClick={() => forget(t.name)}
                    className="text-[13px] text-petal underline-offset-2 hover:underline"
                  >
                    Forget
                  </button>
                </li>
              ))}
            </ul>
            <button onClick={() => forget()} className="mt-4 text-[13px] text-fern underline-offset-2 hover:underline">
              Forget all
            </button>
          </>
        ) : (
          <p className="pt-3 text-[14px] leading-relaxed text-fern">
            None yet. Species you add appear here and are remembered after the server restarts.
          </p>
        )}
      </aside>
    </div>
  );
}
