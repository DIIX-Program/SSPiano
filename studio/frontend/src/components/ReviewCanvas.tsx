"use client";

import React, { useEffect, useRef, useState } from "react";
import { Stage, Layer, Image as KonvaImage, Rect, Text, Transformer } from "react-konva";
import type Konva from "konva";
import { YoloBox } from "@/lib/api";
import { CV_COLORS } from "@/lib/constants";

interface ReviewCanvasProps {
  imageUrl: string;
  imageWidth: number;
  imageHeight: number;
  gtBoxes: YoloBox[];
  predBoxes: YoloBox[];
  draftBoxes: YoloBox[];
  showGt: boolean;
  showPred: boolean;
  showDraft: boolean;
  toolMode: "select" | "draw";
  selectedIdx: number | null;
  onSelectDraft: (idx: number | null) => void;
  onChangeDrafts: (next: YoloBox[]) => void;
  activeBrand: { class_id: number; brand: string };
  zoomCommand: { type: "fit" | "100" | "in" | "out"; seq: number } | null;
}

function yoloToPixel(b: YoloBox, w: number, h: number) {
  if (Array.isArray(b.bbox_xyxy) && b.bbox_xyxy.length === 4) {
    const [x1, y1, x2, y2] = b.bbox_xyxy;
    return {
      x: x1,
      y: y1,
      width: Math.max(1, x2 - x1),
      height: Math.max(1, y2 - y1),
    };
  }
  const bw = (b.width ?? 0) * w;
  const bh = (b.height ?? 0) * h;
  const x = (b.x_center ?? 0) * w - bw / 2;
  const y = (b.y_center ?? 0) * h - bh / 2;
  return { x, y, width: bw, height: bh };
}

function pixelToYolo(
  x: number,
  y: number,
  bw: number,
  bh: number,
  w: number,
  h: number,
  base: { class_id: number; brand: string }
): YoloBox {
  const cx = Math.min(1, Math.max(0, (x + bw / 2) / w));
  const cy = Math.min(1, Math.max(0, (y + bh / 2) / h));
  const nw = Math.min(1, Math.max(0.005, bw / w));
  const nh = Math.min(1, Math.max(0.005, bh / h));
  return {
    class_id: base.class_id,
    brand: base.brand,
    x_center: Number(cx.toFixed(6)),
    y_center: Number(cy.toFixed(6)),
    width: Number(nw.toFixed(6)),
    height: Number(nh.toFixed(6)),
  };
}

export default function ReviewCanvas({
  imageUrl,
  imageWidth,
  imageHeight,
  gtBoxes,
  predBoxes,
  draftBoxes,
  showGt,
  showPred,
  showDraft,
  toolMode,
  selectedIdx,
  onSelectDraft,
  onChangeDrafts,
  activeBrand,
  zoomCommand,
}: ReviewCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const trRef = useRef<Konva.Transformer>(null);
  const shapeRefs = useRef<Record<number, Konva.Rect | null>>({});

  const [imgEl, setImgEl] = useState<HTMLImageElement | null>(null);
  const [stageSize, setStageSize] = useState({ width: 800, height: 560 });
  const [scale, setScale] = useState(1);
  const [pos, setPos] = useState({ x: 0, y: 0 });
  const [drawing, setDrawing] = useState<{
    startX: number;
    startY: number;
    curX: number;
    curY: number;
  } | null>(null);

  useEffect(() => {
    const img = new window.Image();
    img.crossOrigin = "anonymous";
    img.onload = () => setImgEl(img);
    img.src = imageUrl;
  }, [imageUrl]);

  useEffect(() => {
    const updateSize = () => {
      if (!containerRef.current) return;
      const rect = containerRef.current.getBoundingClientRect();
      setStageSize({
        width: Math.max(320, Math.floor(rect.width)),
        height: Math.max(420, Math.floor(rect.height)),
      });
    };
    updateSize();
    window.addEventListener("resize", updateSize);
    return () => window.removeEventListener("resize", updateSize);
  }, []);

  const fitToContainer = () => {
    if (!imageWidth || !imageHeight) return;
    const s = Math.min(
      (stageSize.width - 32) / imageWidth,
      (stageSize.height - 32) / imageHeight,
      2
    );
    const clamped = Math.max(0.1, s);
    setScale(clamped);
    setPos({
      x: (stageSize.width - imageWidth * clamped) / 2,
      y: (stageSize.height - imageHeight * clamped) / 2,
    });
  };

  useEffect(() => {
    const raf = requestAnimationFrame(() => {
      fitToContainer();
    });
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageUrl, imageWidth, imageHeight, stageSize.width, stageSize.height]);

  useEffect(() => {
    if (!zoomCommand) return;
    const raf = requestAnimationFrame(() => {
      if (zoomCommand.type === "fit") fitToContainer();
      else if (zoomCommand.type === "100") {
        setScale(1);
        setPos({
          x: (stageSize.width - imageWidth) / 2,
          y: (stageSize.height - imageHeight) / 2,
        });
      } else if (zoomCommand.type === "in") {
        setScale((s) => Math.min(5, Number((s * 1.2).toFixed(3))));
      } else if (zoomCommand.type === "out") {
        setScale((s) => Math.max(0.1, Number((s / 1.2).toFixed(3))));
      }
    });
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [zoomCommand]);

  useEffect(() => {
    if (!trRef.current) return;
    if (selectedIdx !== null && shapeRefs.current[selectedIdx] && showDraft) {
      trRef.current.nodes([shapeRefs.current[selectedIdx]!]);
    } else {
      trRef.current.nodes([]);
    }
    trRef.current.getLayer()?.batchDraw();
  }, [selectedIdx, draftBoxes, showDraft]);

  const toImageCoords = (stage: Konva.Stage) => {
    const ptr = stage.getPointerPosition();
    if (!ptr) return null;
    return {
      x: (ptr.x - pos.x) / scale,
      y: (ptr.y - pos.y) / scale,
    };
  };

  return (
    <div
      ref={containerRef}
      className="relative h-[560px] w-full overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[#0c0c0e]"
    >
      <Stage
        width={stageSize.width}
        height={stageSize.height}
        scaleX={scale}
        scaleY={scale}
        x={pos.x}
        y={pos.y}
        draggable={toolMode === "select" && !drawing}
        onDragEnd={(e) => {
          if (e.target === e.target.getStage()) {
            setPos({ x: e.target.x(), y: e.target.y() });
          }
        }}
        onWheel={(e) => {
          e.evt.preventDefault();
          const stage = e.target.getStage();
          if (!stage) return;
          const oldScale = scale;
          const pointer = stage.getPointerPosition();
          if (!pointer) return;
          const scaleBy = 1.08;
          const newScale =
            e.evt.deltaY < 0
              ? Math.min(5, oldScale * scaleBy)
              : Math.max(0.1, oldScale / scaleBy);
          const mousePointTo = {
            x: (pointer.x - pos.x) / oldScale,
            y: (pointer.y - pos.y) / oldScale,
          };
          setScale(newScale);
          setPos({
            x: pointer.x - mousePointTo.x * newScale,
            y: pointer.y - mousePointTo.y * newScale,
          });
        }}
        onMouseDown={(e) => {
          const stage = e.target.getStage();
          if (!stage) return;
          if (toolMode === "draw") {
            const pt = toImageCoords(stage);
            if (!pt) return;
            setDrawing({ startX: pt.x, startY: pt.y, curX: pt.x, curY: pt.y });
            return;
          }
          if (e.target === stage || e.target.name() === "bg-image") {
            onSelectDraft(null);
          }
        }}
        onMouseMove={(e) => {
          if (!drawing) return;
          const stage = e.target.getStage();
          if (!stage) return;
          const pt = toImageCoords(stage);
          if (!pt) return;
          setDrawing((d) => (d ? { ...d, curX: pt.x, curY: pt.y } : null));
        }}
        onMouseUp={() => {
          if (!drawing) return;
          const x = Math.min(drawing.startX, drawing.curX);
          const y = Math.min(drawing.startY, drawing.curY);
          const bw = Math.abs(drawing.curX - drawing.startX);
          const bh = Math.abs(drawing.curY - drawing.startY);
          setDrawing(null);
          if (bw > 8 && bh > 8 && imageWidth > 0 && imageHeight > 0) {
            const nextBox = pixelToYolo(
              x,
              y,
              bw,
              bh,
              imageWidth,
              imageHeight,
              activeBrand
            );
            const next = [...draftBoxes, nextBox];
            onChangeDrafts(next);
            onSelectDraft(next.length - 1);
          }
        }}
      >
        <Layer>
          {imgEl && (
            <KonvaImage
              name="bg-image"
              image={imgEl}
              width={imageWidth}
              height={imageHeight}
            />
          )}

          {/* Ground Truth (Read-Only) */}
          {showGt &&
            gtBoxes.map((b, i) => {
              const px = yoloToPixel(b, imageWidth, imageHeight);
              return (
                <React.Fragment key={`gt-${i}`}>
                  <Rect
                    x={px.x}
                    y={px.y}
                    width={px.width}
                    height={px.height}
                    stroke={CV_COLORS.gt}
                    strokeWidth={2 / scale}
                    listening={false}
                  />
                  <Text
                    x={px.x}
                    y={Math.max(0, px.y - 16 / scale)}
                    text={`GT: ${b.brand}`}
                    fontSize={12 / scale}
                    fill={CV_COLORS.gt}
                    listening={false}
                  />
                </React.Fragment>
              );
            })}

          {/* Predictions (Read-Only) */}
          {showPred &&
            predBoxes.map((b, i) => {
              const px = yoloToPixel(b, imageWidth, imageHeight);
              return (
                <React.Fragment key={`pred-${i}`}>
                  <Rect
                    x={px.x}
                    y={px.y}
                    width={px.width}
                    height={px.height}
                    stroke={CV_COLORS.pred}
                    dash={[6 / scale, 4 / scale]}
                    strokeWidth={2 / scale}
                    listening={false}
                  />
                  <Text
                    x={px.x}
                    y={px.y + px.height + 2 / scale}
                    text={`PRED: ${b.brand}${
                      b.score !== undefined ? ` (${b.score.toFixed(2)})` : ""
                    }`}
                    fontSize={11 / scale}
                    fill={CV_COLORS.pred}
                    listening={false}
                  />
                </React.Fragment>
              );
            })}

          {/* Reviewer Drafts (Editable) */}
          {showDraft &&
            draftBoxes.map((b, i) => {
              const px = yoloToPixel(b, imageWidth, imageHeight);
              const isSel = selectedIdx === i;
              const isRejected = b.decision === "REJECTED";
              const boxColor = isSel
                ? CV_COLORS.selected
                : isRejected
                ? CV_COLORS.uncertain
                : CV_COLORS.draft;
              return (
                <React.Fragment key={`draft-${i}`}>
                  <Rect
                    ref={(node) => {
                      shapeRefs.current[i] = node;
                    }}
                    x={px.x}
                    y={px.y}
                    width={px.width}
                    height={px.height}
                    stroke={boxColor}
                    dash={isRejected ? [5 / scale, 4 / scale] : undefined}
                    strokeWidth={2.5 / scale}
                    draggable={toolMode === "select"}
                    onClick={() => onSelectDraft(i)}
                    onTap={() => onSelectDraft(i)}
                    onDragEnd={(e) => {
                      const updated = draftBoxes.map((item, idx) =>
                        idx === i
                          ? {
                              ...pixelToYolo(
                                e.target.x(),
                                e.target.y(),
                                px.width,
                                px.height,
                                imageWidth,
                                imageHeight,
                                item
                              ),
                              decision: item.decision ?? "APPROVED",
                            }
                          : item
                      );
                      onChangeDrafts(updated);
                    }}
                    onTransformEnd={(e) => {
                      const node = e.target;
                      const sx = node.scaleX();
                      const sy = node.scaleY();
                      node.scaleX(1);
                      node.scaleY(1);
                      const nw = Math.max(5, node.width() * sx);
                      const nh = Math.max(5, node.height() * sy);
                      const updated = draftBoxes.map((item, idx) =>
                        idx === i
                          ? {
                              ...pixelToYolo(
                                node.x(),
                                node.y(),
                                nw,
                                nh,
                                imageWidth,
                                imageHeight,
                                item
                              ),
                              decision: item.decision ?? "APPROVED",
                            }
                          : item
                      );
                      onChangeDrafts(updated);
                    }}
                  />
                  <Text
                    x={px.x}
                    y={Math.max(0, px.y - 16 / scale)}
                    text={`${isRejected ? "REJECTED" : "APPROVED"}: ${b.brand}`}
                    fontSize={12 / scale}
                    fill={boxColor}
                    listening={false}
                  />
                </React.Fragment>
              );
            })}

          {drawing && (
            <Rect
              x={Math.min(drawing.startX, drawing.curX)}
              y={Math.min(drawing.startY, drawing.curY)}
              width={Math.abs(drawing.curX - drawing.startX)}
              height={Math.abs(drawing.curY - drawing.startY)}
              stroke={CV_COLORS.selected}
              strokeWidth={2 / scale}
              dash={[4 / scale, 4 / scale]}
            />
          )}

          <Transformer ref={trRef} rotateEnabled={false} keepRatio={false} />
        </Layer>
      </Stage>

      <div className="pointer-events-none absolute bottom-2 left-2 rounded bg-black/70 px-2 py-1 font-mono text-[11px] text-zinc-300">
        {Math.round(scale * 100)}% · {imageWidth}×{imageHeight}px · Mode: {toolMode.toUpperCase()}
      </div>
    </div>
  );
}
