"use client";

import React, { Suspense, useEffect, useState } from "react";
import dynamic from "next/dynamic";
import { useSearchParams, useRouter } from "next/navigation";
import {
  ZoomIn,
  ZoomOut,
  Maximize2,
  MousePointer2,
  SquarePlus,
  Undo2,
  Redo2,
  Save,
  Copy,
  Trash2,
  Check,
  X,
  Download,
} from "lucide-react";
import {
  studioApi,
  DatasetItem,
  ReviewDetail,
  YoloBox,
  imageUrl,
} from "@/lib/api";
import { BRANDS, BRAND_ID_TO_NAME } from "@/lib/constants";
import { useI18n } from "@/lib/i18n";
import { Badge, Button, Card, Skeleton } from "@/components/ui";
import { useToast } from "@/components/ToastProvider";

const ReviewCanvas = dynamic(() => import("@/components/ReviewCanvas"), {
  ssr: false,
  loading: () => <Skeleton className="h-[560px] w-full" />,
});

function ReviewStudioInner() {
  const { t } = useI18n();
  const searchParams = useSearchParams();
  const router = useRouter();
  const { pushToast } = useToast();

  const [navItems, setNavItems] = useState<DatasetItem[]>([]);
  const [navSplit, setNavSplit] = useState("ALL");
  const paramSplit = searchParams.get("split");
  const paramFile = searchParams.get("filename");
  const activeSplit = paramSplit || navItems[0]?.split || "test";
  const activeFile = paramFile || navItems[0]?.filename || "";

  const [detail, setDetail] = useState<ReviewDetail | null>(null);
  const [loadedPair, setLoadedPair] = useState("");
  const currentPair = `${activeSplit}::${activeFile}`;
  const loading = Boolean(activeFile) && loadedPair !== currentPair;
  const [saving, setSaving] = useState(false);

  const [showGt, setShowGt] = useState(true);
  const [showPred, setShowPred] = useState(true);
  const [showDraft, setShowDraft] = useState(true);
  const [toolMode, setToolMode] = useState<"select" | "draw">("select");
  const [activeBrandId, setActiveBrandId] = useState(0);
  const [zoomCmd, setZoomCmd] = useState<{
    type: "fit" | "100" | "in" | "out";
    seq: number;
  } | null>(null);

  const [draftBoxes, setDraftBoxes] = useState<YoloBox[]>([]);
  const [history, setHistory] = useState<YoloBox[][]>([]);
  const [redoStack, setRedoStack] = useState<YoloBox[][]>([]);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [status, setStatus] = useState<"PENDING" | "APPROVED" | "REJECTED" | "FLAGGED">("PENDING");
  const [notes, setNotes] = useState("");

  useEffect(() => {
    studioApi
      .dataset({ split: navSplit, page: 1, page_size: 120 })
      .then((res) => {
        setNavItems(res.items);
      });
  }, [navSplit]);

  useEffect(() => {
    if (!activeFile || !activeSplit) return;
    let cancelled = false;
    const pairKey = `${activeSplit}::${activeFile}`;
    studioApi
      .reviewDetail(activeSplit, activeFile)
      .then((res) => {
        if (cancelled) return;
        setDetail(res);
        const initialDrafts = res.review_draft?.boxes ?? [];
        setDraftBoxes(initialDrafts);
        setHistory([]);
        setRedoStack([]);
        setSelectedIdx(null);
        setStatus(res.review_draft?.status ?? "PENDING");
        setNotes(res.review_draft?.notes ?? "");
        setLoadedPair(pairKey);
      })
      .catch((err) => {
        if (!cancelled) {
          pushToast(err instanceof Error ? err.message : "Load failed", "error");
          setLoadedPair(pairKey);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeSplit, activeFile, pushToast]);

  const updateDraftsWithHistory = (next: YoloBox[]) => {
    setHistory((h) => [...h.slice(-24), draftBoxes]);
    setRedoStack([]);
    setDraftBoxes(next);
  };

  const handleUndo = () => {
    if (history.length === 0) return;
    const prev = history[history.length - 1];
    setRedoStack((r) => [...r, draftBoxes]);
    setHistory((h) => h.slice(0, -1));
    setDraftBoxes(prev);
  };

  const handleRedo = () => {
    if (redoStack.length === 0) return;
    const next = redoStack[redoStack.length - 1];
    setHistory((h) => [...h, draftBoxes]);
    setRedoStack((r) => r.slice(0, -1));
    setDraftBoxes(next);
  };

  const handleSave = async () => {
    if (!detail) return;
    setSaving(true);
    try {
      await studioApi.saveReview(detail.filename, {
        split: detail.split,
        status,
        notes,
        boxes: draftBoxes,
      });
      pushToast(`Saved review draft for ${detail.filename}`, "success");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Save failed", "error");
    } finally {
      setSaving(false);
    }
  };

  const predToDraftBox = (p: YoloBox, decision: "APPROVED" | "REJECTED"): YoloBox | null => {
    if (!detail || !detail.width || !detail.height) return null;
    if (Array.isArray(p.bbox_xyxy) && p.bbox_xyxy.length === 4) {
      const [x1, y1, x2, y2] = p.bbox_xyxy;
      const bw = Math.max(1, x2 - x1);
      const bh = Math.max(1, y2 - y1);
      return {
        class_id: p.class_id,
        brand: p.brand,
        x_center: Number(Math.min(1, Math.max(0, (x1 + bw / 2) / detail.width)).toFixed(6)),
        y_center: Number(Math.min(1, Math.max(0, (y1 + bh / 2) / detail.height)).toFixed(6)),
        width: Number(Math.min(1, Math.max(0.005, bw / detail.width)).toFixed(6)),
        height: Number(Math.min(1, Math.max(0.005, bh / detail.height)).toFixed(6)),
        decision,
      };
    }
    return {
      class_id: p.class_id,
      brand: p.brand,
      x_center: p.x_center ?? 0.5,
      y_center: p.y_center ?? 0.5,
      width: p.width ?? 0.1,
      height: p.height ?? 0.1,
      decision,
    };
  };

  const handleExportApproved = async () => {
    try {
      const res = await studioApi.exportApproved();
      pushToast(
        `Đã xuất ${res.exported_images} ảnh (${res.approved_boxes} khung APPROVED, ${res.rejected_boxes} REJECTED) vào ${res.export_dir}`,
        "success"
      );
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Export failed", "error");
    }
  };

  const selectImage = (item: DatasetItem) => {
    router.replace(
      `/review?split=${encodeURIComponent(item.split)}&filename=${encodeURIComponent(item.filename)}`
    );
  };

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
      {/* Left Navigator */}
      <Card className="xl:col-span-2 flex flex-col p-3 max-h-[680px]">
        <div className="mb-2 flex items-center justify-between gap-2">
          <span className="text-xs font-semibold">{t.review.images}</span>
          <select
            value={navSplit}
            onChange={(e) => setNavSplit(e.target.value)}
            className="h-6 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-1.5 text-[11px]"
          >
            <option value="ALL">ALL</option>
            <option value="train">train</option>
            <option value="val">val</option>
            <option value="test">test</option>
          </select>
        </div>
        <div className="flex-1 space-y-1 overflow-y-auto pr-1">
          {navItems.map((item) => {
            const isActive =
              item.filename === activeFile && item.split === activeSplit;
            return (
              <button
                key={`${item.split}-${item.filename}`}
                type="button"
                onClick={() => selectImage(item)}
                className={`flex w-full items-center justify-between rounded px-2 py-1.5 text-left text-[11px] cursor-pointer ${
                  isActive
                    ? "bg-[var(--accent-orange-soft)] text-[var(--accent-orange)] border border-orange-500/30"
                    : "hover:bg-[var(--bg-surface-2)] text-[var(--text-secondary)]"
                }`}
              >
                <span className="truncate font-mono">{item.filename}</span>
                <span className="ml-1 shrink-0 font-mono text-[10px] opacity-70">
                  {item.split[0].toUpperCase()}
                </span>
              </button>
            );
          })}
        </div>
      </Card>

      {/* Center Canvas */}
      <div className="xl:col-span-7 space-y-3">
        <Card className="flex flex-wrap items-center justify-between gap-2 p-2.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <Button
              size="sm"
              variant={toolMode === "select" ? "primary" : "secondary"}
              onClick={() => setToolMode("select")}
            >
              <MousePointer2 className="h-3.5 w-3.5" /> {t.review.selectPan}
            </Button>
            <Button
              size="sm"
              variant={toolMode === "draw" ? "primary" : "secondary"}
              onClick={() => setToolMode("draw")}
            >
              <SquarePlus className="h-3.5 w-3.5" /> {t.review.drawDraft}
            </Button>
            <select
              value={activeBrandId}
              onChange={(e) => setActiveBrandId(Number(e.target.value))}
              className="h-7 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 text-xs"
            >
              {BRANDS.map((b, idx) => (
                <option key={b} value={idx}>
                  {idx}: {b}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <Button
              size="sm"
              onClick={() => setZoomCmd((z) => ({ type: "in", seq: (z?.seq ?? 0) + 1 }))}
              title="Zoom In"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </Button>
            <Button
              size="sm"
              onClick={() => setZoomCmd((z) => ({ type: "out", seq: (z?.seq ?? 0) + 1 }))}
              title="Zoom Out"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </Button>
            <Button
              size="sm"
              onClick={() => setZoomCmd((z) => ({ type: "fit", seq: (z?.seq ?? 0) + 1 }))}
            >
              <Maximize2 className="h-3.5 w-3.5" /> {t.review.fit}
            </Button>
            <Button
              size="sm"
              onClick={() => setZoomCmd((z) => ({ type: "100", seq: (z?.seq ?? 0) + 1 }))}
            >
              100%
            </Button>
            <Button size="sm" disabled={history.length === 0} onClick={handleUndo}>
              <Undo2 className="h-3.5 w-3.5" />
            </Button>
            <Button size="sm" disabled={redoStack.length === 0} onClick={handleRedo}>
              <Redo2 className="h-3.5 w-3.5" />
            </Button>
          </div>
        </Card>

        {loading || !detail ? (
          <Skeleton className="h-[560px] w-full" />
        ) : (
          <ReviewCanvas
            imageUrl={imageUrl(detail.split, detail.filename)}
            imageWidth={detail.width}
            imageHeight={detail.height}
            gtBoxes={detail.gt_boxes}
            predBoxes={detail.predictions}
            draftBoxes={draftBoxes}
            showGt={showGt}
            showPred={showPred}
            showDraft={showDraft}
            toolMode={toolMode}
            selectedIdx={selectedIdx}
            onSelectDraft={setSelectedIdx}
            onChangeDrafts={updateDraftsWithHistory}
            activeBrand={{
              class_id: activeBrandId,
              brand: BRAND_ID_TO_NAME[activeBrandId] ?? "Yamaha",
            }}
            zoomCommand={zoomCmd}
          />
        )}

        <div className="flex flex-wrap items-center gap-4 text-xs">
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={showGt}
              onChange={(e) => setShowGt(e.target.checked)}
            />
            <span className="h-2.5 w-2.5 rounded-sm bg-[#22c55e]" />
            <span>{t.review.gtLabel}</span>
          </label>
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={showPred}
              onChange={(e) => setShowPred(e.target.checked)}
            />
            <span className="h-2.5 w-2.5 rounded-sm bg-[#ef4444]" />
            <span>{t.review.predLabel}</span>
          </label>
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={showDraft}
              onChange={(e) => setShowDraft(e.target.checked)}
            />
            <span className="h-2.5 w-2.5 rounded-sm bg-[#f59e0b]" />
            <span>{t.review.draftLabel}</span>
          </label>
        </div>
      </div>

      {/* Right Inspector */}
      <Card className="xl:col-span-3 flex flex-col gap-3 p-3.5 max-h-[680px] overflow-y-auto">
        {detail && (
          <>
            <div className="border-b border-[var(--border-subtle)] pb-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="truncate font-mono text-xs font-semibold">
                  {detail.filename}
                </span>
                <Badge tone="neutral">{detail.split}</Badge>
              </div>
              <p className="mt-1 font-mono text-[11px] text-[var(--text-muted)]">
                {detail.width}×{detail.height}px · GT read-only
              </p>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold">
                  Ground Truth ({detail.gt_boxes.length})
                </span>
                <Button
                  size="sm"
                  onClick={() => updateDraftsWithHistory([...detail.gt_boxes])}
                >
                  <Copy className="h-3 w-3" /> {t.review.copyGt}
                </Button>
              </div>
              {detail.gt_boxes.map((b, idx) => (
                <div
                  key={idx}
                  className="rounded border border-emerald-500/25 bg-emerald-500/5 px-2 py-1 font-mono text-[11px]"
                >
                  {b.brand}: ({b.x_center.toFixed(3)}, {b.y_center.toFixed(3)},{" "}
                  {b.width.toFixed(3)}, {b.height.toFixed(3)})
                </div>
              ))}
            </div>

            <div className="space-y-1.5">
              <span className="text-xs font-semibold">
                Historical Predictions ({detail.predictions.length})
              </span>
              {detail.predictions.length === 0 ? (
                <p className="text-[11px] text-[var(--text-muted)]">
                  {t.review.noPreds}
                </p>
              ) : (
                detail.predictions.map((p, idx) => (
                  <div
                    key={idx}
                    className="flex items-center justify-between gap-2 rounded border border-red-500/25 bg-red-500/5 px-2 py-1.5 font-mono text-[11px]"
                  >
                    <span className="truncate">
                      {p.brand} {p.score !== undefined ? p.score.toFixed(2) : ""} ·{" "}
                      {p.model ?? p.source ?? ""}
                    </span>
                    <div className="flex shrink-0 items-center gap-1">
                      <button
                        type="button"
                        title="Đồng ý khung này để máy học (APPROVED)"
                        onClick={() => {
                          const box = predToDraftBox(p, "APPROVED");
                          if (box) updateDraftsWithHistory([...draftBoxes, box]);
                        }}
                        className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-500 hover:bg-emerald-500/25 cursor-pointer"
                      >
                        <Check className="inline h-3 w-3" /> Duyệt
                      </button>
                      <button
                        type="button"
                        title="Từ chối khung dự đoán sai (REJECTED)"
                        onClick={() => {
                          const box = predToDraftBox(p, "REJECTED");
                          if (box) updateDraftsWithHistory([...draftBoxes, box]);
                        }}
                        className="rounded border border-red-500/40 bg-red-500/15 px-1.5 py-0.5 text-[10px] text-red-500 hover:bg-red-500/25 cursor-pointer"
                      >
                        <X className="inline h-3 w-3" /> Loại
                      </button>
                    </div>
                  </div>
                ))
              )}
            </div>

            <div className="space-y-2 border-t border-[var(--border-subtle)] pt-2.5">
              <span className="text-xs font-semibold">
                Reviewer Drafts ({draftBoxes.length})
              </span>
              {draftBoxes.map((b, idx) => (
                <div
                  key={idx}
                  onClick={() => setSelectedIdx(idx)}
                  className={`space-y-1.5 rounded border p-2 text-xs cursor-pointer ${
                    selectedIdx === idx
                      ? "border-cyan-500 bg-cyan-500/10"
                      : "border-amber-500/30 bg-amber-500/5"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <select
                      value={b.class_id}
                      onChange={(e) => {
                        const cid = Number(e.target.value);
                        const next = draftBoxes.map((item, i) =>
                          i === idx
                            ? {
                                ...item,
                                class_id: cid,
                                brand: BRAND_ID_TO_NAME[cid] ?? "Yamaha",
                              }
                            : item
                        );
                        updateDraftsWithHistory(next);
                      }}
                      className="h-6 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
                    >
                      {BRANDS.map((br, bi) => (
                        <option key={br} value={bi}>
                          {bi}: {br}
                        </option>
                      ))}
                    </select>
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          const next = draftBoxes.map((item, i) =>
                            i === idx
                              ? {
                                  ...item,
                                  decision: (item.decision === "REJECTED"
                                    ? "APPROVED"
                                    : "REJECTED") as "APPROVED" | "REJECTED",
                                }
                              : item
                          );
                          updateDraftsWithHistory(next);
                        }}
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-mono cursor-pointer ${
                          b.decision === "REJECTED"
                            ? "border-zinc-500/40 bg-zinc-500/15 text-zinc-400"
                            : "border-emerald-500/40 bg-emerald-500/15 text-emerald-500"
                        }`}
                      >
                        {b.decision === "REJECTED" ? "REJECTED" : "APPROVED"}
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          updateDraftsWithHistory(draftBoxes.filter((_, i) => i !== idx));
                          setSelectedIdx(null);
                        }}
                        className="text-red-500 hover:text-red-400 cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                  <div className="grid grid-cols-4 gap-1 font-mono text-[10px]">
                    {(["x_center", "y_center", "width", "height"] as const).map((k) => (
                      <input
                        key={k}
                        type="number"
                        step="0.005"
                        min="0"
                        max="1"
                        value={b[k]}
                        onChange={(e) => {
                          const val = Math.min(1, Math.max(0, Number(e.target.value)));
                          const next = draftBoxes.map((item, i) =>
                            i === idx ? { ...item, [k]: val } : item
                          );
                          updateDraftsWithHistory(next);
                        }}
                        className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-1 py-0.5"
                      />
                    ))}
                  </div>
                </div>
              ))}
            </div>

            <div className="space-y-2 border-t border-[var(--border-subtle)] pt-2.5">
              <label className="block text-[11px] font-medium text-[var(--text-secondary)]">
                {t.review.decision}
              </label>
              <select
                value={status}
                onChange={(e) =>
                  setStatus(
                    e.target.value as "PENDING" | "APPROVED" | "REJECTED" | "FLAGGED"
                  )
                }
                className="h-7 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 text-xs"
              >
                <option value="PENDING">PENDING</option>
                <option value="APPROVED">APPROVED</option>
                <option value="FLAGGED">FLAGGED</option>
                <option value="REJECTED">REJECTED</option>
              </select>

              <textarea
                rows={3}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder={t.review.notesPlaceholder}
                className="w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] p-2 text-xs outline-none focus:border-[var(--accent-orange)]"
              />

              <Button
                variant="primary"
                className="w-full"
                disabled={saving}
                onClick={handleSave}
              >
                <Save className="h-3.5 w-3.5" />
                {saving ? t.review.saving : t.review.saveBtn}
              </Button>

              <Button
                variant="secondary"
                className="w-full"
                onClick={handleExportApproved}
              >
                <Download className="h-3.5 w-3.5" />
                Xuất dữ liệu học (YOLO)
              </Button>
            </div>
          </>
        )}
      </Card>
    </div>
  );
}

export default function ReviewPage() {
  return (
    <Suspense fallback={<Skeleton className="h-[600px] w-full" />}>
      <ReviewStudioInner />
    </Suspense>
  );
}
