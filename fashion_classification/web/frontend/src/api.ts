export type Product = {
  index: number;
  source: "gallery" | "clip";
  score: number;
  name: string;
  type: string;
  colour: string;
  gender?: string;
  usage?: string;
  thumb: string;
};

export type Info = {
  model: string | null;
  product_types: string[];
  tags: string[];
  catalogue_size: number;
  text_catalogue_size: number;
  features: { photo: boolean; similar: boolean; text: boolean; sketch: boolean };
  device: string;
};

export type Analysis = {
  type: { label: string; p: number; top: { label: string; p: number }[] };
  tags: { task: string; label: string; p: number }[];
  unsure: boolean;
  score: number;
  threshold: number | null;
  input: string;
  gradcam: string | null;
  similar: Product[];
};

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch {
    throw new Error("Can't reach the StyleLens server. Start it with: python web/backend/main.py");
  }
  if (!res.ok) {
    let msg = `The server returned an error (${res.status}).`;
    try {
      const body = await res.json();
      if (body?.detail) msg = String(body.detail);
    } catch {
      /* keep default */
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  info: () => request<Info>("/api/info"),
  examples: () => request<Product[]>("/api/examples?n=8"),
  analyze: (file: Blob) => {
    const fd = new FormData();
    fd.append("file", file, "photo.jpg");
    return request<Analysis>("/api/analyze", { method: "POST", body: fd });
  },
  searchText: (query: string) =>
    request<{ query: string; results: Product[] }>("/api/search/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, k: 24 }),
    }),
  searchSketch: (png: Blob) => {
    const fd = new FormData();
    fd.append("file", png, "sketch.png");
    return request<{ results: Product[] }>("/api/search/sketch", { method: "POST", body: fd });
  },
};

/** Myntra base colours -> swatch fill */
export const SWATCH: Record<string, string> = {
  Black: "#141414", White: "#ffffff", "Off White": "#f4f1e8", Cream: "#f1e6c8", Beige: "#d9c6a5", Grey: "#8d9099",
  "Grey Melange": "#a9abb3", Charcoal: "#3b3e45", Silver: "#c7cbd1", Steel: "#7a8794", Blue: "#2f5fc4",
  "Navy Blue": "#1d2a57", "Turquoise Blue": "#2fb5b8", Teal: "#1d7f7f", "Sea Green": "#3b9b76", Green: "#2f8a3e",
  Olive: "#6f7436", "Lime Green": "#9ccc2e", "Fluorescent Green": "#7cff4f", Red: "#c4303a", Maroon: "#6d1a24",
  Burgundy: "#7a1f36", Pink: "#e8879c", Rose: "#d9597a", Magenta: "#c2287f", Peach: "#f4b493", Orange: "#e77b2c",
  Rust: "#b5532a", Mustard: "#d1a227", Yellow: "#f2cf3a", Gold: "#c9a227", Copper: "#b8733a", Bronze: "#9c6b30",
  Brown: "#6e4a2f", "Coffee Brown": "#4b3222", "Mushroom Brown": "#8d7b6a", Tan: "#c19a6b", Khaki: "#b9a77a",
  Taupe: "#8b7d70", Nude: "#e3c2a6", Skin: "#e9c3a0", Purple: "#6c3aa1", Lavender: "#b9a4e0", Mauve: "#b28aa6",
  Metallic: "#a9adb5",
};

export function swatch(colour?: string) {
  if (!colour) return undefined;
  if (colour === "Multi") return "conic-gradient(#c4303a, #efd35a, #2f8a3e, #2f5fc4, #c4303a)";
  return SWATCH[colour] ?? "#cfd2dc";
}

export const pct = (p: number) => `${Math.round(p * 100)}%`;
