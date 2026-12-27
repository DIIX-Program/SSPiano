# SSPiano Studio — Design Direction ("Precision Meets Clarity")

## 1. Target Directory Architecture (Independent of `ai-website-cloner-template`)

```text
SSPiano/
├── studio/
│   ├── frontend/          # Standalone Next.js 16 + React 19 + TS + Tailwind v4 + Konva UI
│   └── backend/           # FastAPI app wrapping existing src/sspiano/ & SQLite Studio DB
├── start-studio.ps1
└── stop-studio.ps1
```

## 2. Visual & Semantic System

- **Dark Mode**: Deep charcoal background (`#0b0c0e`), elevated surface (`#14161a`), secondary surface (`#1c1f24`), subtle `1px` border (`#272a30`), warm white text (`#f4f4f5`), muted grey (`#9ca3af`), warm orange accent (`#f97316`).
- **Light Mode**: Warm off-white background (`#f8f8f7`), white surface (`#ffffff`), neutral light grey (`#f1f1ef`), soft border (`#e4e4e7`), deep charcoal text (`#18181b`), muted grey (`#71717a`), accessible orange accent (`#ea580c`).
- **Fixed Semantic CV Overlay Colors (Theme-Invariant)**:
  - Ground Truth: Green (`#22c55e`)
  - Model Prediction: Red (`#ef4444`)
  - Reviewer Draft: Amber (`#f59e0b`)
  - Selected Object: Cyan (`#06b6d4`)
  - Uncertain: Neutral Grey (`#9ca3af`)

## 3. Navigation Routes (8 Pages)

1. `/` — Overview Dashboard
2. `/dataset` — Dataset Explorer (Scenes + Templates)
3. `/review` — Image Review Studio (3-panel Konva annotation workbench)
4. `/detection` — Detection Lab (Upload/select + serialized GPU inference queue)
5. `/experiments` — Experiment Inspector (Tasks 03–12 real CSVs & sandbox runs)
6. `/orb` — ORB Inspector (Template vs Scene pipeline debugger)
7. `/queue` — Review Queue (Inbox-style FP/FN/Invalid/Ambiguous triage)
8. `/settings` — Settings & System Diagnostics
