export type Info = {
  model: string;
  head: string;
  n_species: number;
  taught: { name: string; photos: number }[];
  can_teach: boolean;
  threshold: number | null;
  device: string;
};

export type Identification = {
  label: string;
  p: number;
  taught: boolean;
  top: { label: string; p: number; taught: boolean }[];
  unknown: boolean;
  score: number;
  threshold: number | null;
  input: string;
  gradcam: string;
};

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch {
    throw new Error("Can't reach the FloraLens server. Start it with: python web/backend/main.py");
  }
  if (!res.ok) {
    let msg = `The server returned an error (${res.status}).`;
    try {
      const b = await res.json();
      if (b?.detail) msg = String(b.detail);
    } catch {
      /* keep default */
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  info: () => request<Info>("/api/info"),
  species: () => request<string[]>("/api/species"),
  identify: (file: Blob) => {
    const fd = new FormData();
    fd.append("file", file, "flower.jpg");
    return request<Identification>("/api/identify", { method: "POST", body: fd });
  },
  teach: (name: string, files: File[]) => {
    const fd = new FormData();
    fd.append("name", name);
    files.forEach((f) => fd.append("files", f, f.name));
    return request<Info & { name: string; photos: number }>("/api/teach", { method: "POST", body: fd });
  },
  forget: (name?: string) =>
    request<Info>(name ? `/api/taught/${encodeURIComponent(name)}` : "/api/taught", { method: "DELETE" }),
};

export const pct = (p: number) => `${Math.round(p * 100)}%`;
export const title = (s: string) => s.replace(/(^|[\s-])\w/g, (c) => c.toUpperCase());
