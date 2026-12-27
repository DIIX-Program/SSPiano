export const BRANDS = [
  "Yamaha",
  "Roland",
  "Kawai",
  "Casio",
  "Bosendorfer",
  "Fazioli",
] as const;

export const BRAND_ID_TO_NAME: Record<number, string> = {
  0: "Yamaha",
  1: "Roland",
  2: "Kawai",
  3: "Casio",
  4: "Bosendorfer",
  5: "Fazioli",
};

export const CV_COLORS = {
  gt: "#22c55e",
  pred: "#ef4444",
  draft: "#f59e0b",
  selected: "#06b6d4",
  uncertain: "#9ca3af",
} as const;
