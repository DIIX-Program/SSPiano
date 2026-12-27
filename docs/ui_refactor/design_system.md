# SSPiano Studio — Design System

## 1. Visual Philosophy
Volaro-inspired monochrome foundation (`#09090b` Dark / `#fafafa` Light) with neutral grey surfaces, thin `1px` borders, generous whitespace, tabular `JetBrains Mono` readouts for CV metrics/coordinates, and a single restrained orange accent (`#f97316`) for primary actions and active states.

## 2. Color Tokens
| Token | Dark | Light | Purpose |
|---|---|---|---|
| `--bg-app` | `#09090b` | `#fafafa` | Application canvas |
| `--bg-surface` | `#111114` | `#ffffff` | Cards, sidebar, header |
| `--bg-surface-2` | `#18181b` | `#f4f4f5` | Inputs, nested rows |
| `--border-subtle` | `#27272a` | `#e4e4e7` | 1px card & table dividers |
| `--accent-orange` | `#f97316` | `#f97316` | Primary CTA & active nav |

## 3. Fixed Semantic CV Overlay Tokens
Never overridden by Light/Dark theme toggles:
- **Ground Truth (Read-Only)**: `#22c55e` (Green)
- **Model Prediction (Read-Only)**: `#ef4444` (Red, dashed)
- **Reviewer Draft (Editable)**: `#f59e0b` (Amber)
- **Active Selection**: `#06b6d4` (Cyan)
- **Uncertain / Flagged**: `#9ca3af` (Grey)
