# SSPiano Studio — Component Inventory

| Component | Path | Purpose |
|---|---|---|
| `AppShell` | `studio/frontend/src/components/AppShell.tsx` | Collapsible desktop sidebar, mobile drawer, topbar breadcrumbs, theme toggle, `Cmd/Ctrl+K` Command Palette, FastAPI health indicator |
| `ToastProvider` | `studio/frontend/src/components/ToastProvider.tsx` | Non-blocking toast notifications for save/upload/job feedback |
| `ui.tsx` | `studio/frontend/src/components/ui.tsx` | `Card`, `Button`, `Badge`, `EmptyState`, `Skeleton`, `cn` |
| `ReviewCanvas` | `studio/frontend/src/components/ReviewCanvas.tsx` | `react-konva` zoom/pan/draw/drag/resize canvas keeping GT/Predictions read-only and Reviewer Drafts editable in normalized YOLO `xywh` |
| `OverviewPage` | `studio/frontend/src/app/page.tsx` | Dataset KPIs, full-scene benchmark summary, priority queue preview, recent GPU jobs |
| `DatasetPage` | `studio/frontend/src/app/dataset/page.tsx` | Grid/Table explorer for 368 scene images + 72 manufacturer templates |
| `ReviewPage` | `studio/frontend/src/app/review/page.tsx` | 3-panel Review Studio with Undo/Redo, numeric coordinate editor, and SQLite persistence |
| `DetectionPage` | `studio/frontend/src/app/detection/page.tsx` | Upload `UNASSIGNED` photos, run frozen profiles via serialized GPU queue |
| `ExperimentsPage` | `studio/frontend/src/app/experiments/page.tsx` | Live CSV tables from Tasks 03–12 (ResNet18 crop classification strictly separated) |
| `OrbPage` | `studio/frontend/src/app/orb/page.tsx` | ORB + Hamming KNN + Ratio Test + RANSAC Homography debugger + self-match sanity check |
| `QueuePage` | `studio/frontend/src/app/queue/page.tsx` | Triage inbox linking directly to `/review` |
| `SettingsPage` | `studio/frontend/src/app/settings/page.tsx` | Read-only system diagnostics, dataset path, CUDA status |
