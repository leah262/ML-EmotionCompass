/**
 * Presentation-aligned state metadata.
 *
 * The backend remains the source of truth at runtime; these values provide a
 * stable first render while `/api/meta` is loading.
 */
export const STATE_ORDER = [
  "Engaged",
  "Interested",
  "Bored",
  "Uncomfortable",
];

export const STATE_COLORS = {
  Engaged: "#22c55e",
  Interested: "#3b82f6",
  Bored: "#6b7280",
  Uncomfortable: "#f97316",
};

export const STATE_ICONS = {
  Engaged: "↗",
  Interested: "✦",
  Bored: "—",
  Uncomfortable: "!",
};

export const FEATURE_COLORS = [
  "#0d9488",
  "#0284c7",
  "#7c3aed",
  "#ea580c",
  "#e11d48",
  "#ca8a04",
  "#0891b2",
];
