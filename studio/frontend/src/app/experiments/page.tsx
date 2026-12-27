"use client";

import React, { useEffect, useState } from "react";
import { studioApi, InferenceJob } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { Badge, Card, Skeleton } from "@/components/ui";

function DataTable({
  rows,
  title,
  subtitle,
  badge,
}: {
  rows: Record<string, unknown>[];
  title: string;
  subtitle?: string;
  badge?: string;
}) {
  if (!rows || rows.length === 0) {
    return (
      <Card className="p-4">
        <h2 className="text-sm font-semibold">{title}</h2>
        <p className="mt-2 text-xs text-[var(--text-muted)]">No records found in artifact CSV.</p>
      </Card>
    );
  }
  const cols = Object.keys(rows[0]);
  return (
    <Card className="p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold">{title}</h2>
          {subtitle && (
            <p className="text-[11px] text-[var(--text-secondary)]">{subtitle}</p>
          )}
        </div>
        {badge && <Badge tone="orange">{badge}</Badge>}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]">
              {cols.map((c) => (
                <th key={c} className="py-2 pr-3 font-medium whitespace-nowrap">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, idx) => (
              <tr
                key={idx}
                className="border-b border-[var(--border-subtle)]/60 last:border-0"
              >
                {cols.map((c) => (
                  <td key={c} className="py-2 pr-3 font-mono text-[11px] whitespace-nowrap">
                    {String(r[c] ?? "")}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

export default function ExperimentsPage() {
  const { lang, t } = useI18n();
  const [loading, setLoading] = useState(true);
  const [data, setData] = useState<{
    full_scene_detection: Record<string, unknown>[];
    yolo_per_brand: Record<string, unknown>[];
    owlv2_task11_per_brand: Record<string, unknown>[];
    resnet18_classification: Record<string, unknown>[];
    color_analysis_task03: Record<string, unknown>[];
    backprojection_task04: Record<string, unknown>[];
    sandbox_jobs: InferenceJob[];
  } | null>(null);

  useEffect(() => {
    studioApi
      .experiments()
      .then((res) => setData(res))
      .finally(() => setLoading(false));
  }, []);

  if (loading || !data) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-44" />
        <Skeleton className="h-44" />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold tracking-tight">{t.experiments.title}</h1>
        <p className="text-xs text-[var(--text-secondary)]">
          {t.experiments.subtitle}
        </p>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <Card className="p-3">
          <div className="text-xs font-semibold text-[var(--accent-orange)]">
            Precision (Độ chính xác)
          </div>
          <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
            {lang === "vi"
              ? "Trong tổng số khung mô hình đoán ra, có bao nhiêu % là đúng logo thật (càng cao càng ít đoán nhầm)."
              : "Percentage of predicted boxes that are true logos (fewer false positives)."}
          </p>
        </Card>
        <Card className="p-3">
          <div className="text-xs font-semibold text-emerald-500">
            Recall (Độ phủ / Tìm đủ)
          </div>
          <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
            {lang === "vi"
              ? "Trong tổng số logo thật có trong ảnh Test, mô hình tìm được bao nhiêu % (càng cao càng ít bỏ sót)."
              : "Percentage of ground-truth logos successfully detected (fewer missed logos)."}
          </p>
        </Card>
        <Card className="p-3">
          <div className="text-xs font-semibold text-cyan-500">
            F1-Score &amp; mAP50 (IoU ≥ 0.5)
          </div>
          <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
            {lang === "vi"
              ? "Điểm cân bằng giữa Precision và Recall khi khung dự đoán khớp >= 50% diện tích với Ground Truth."
              : "Harmonic balance of Precision and Recall evaluated at IoU >= 0.50."}
          </p>
        </Card>
      </div>

      <DataTable
        title={t.experiments.fullScene}
        subtitle={t.experiments.fullSceneSub}
        badge="FULL-SCENE DETECTION"
        rows={data.full_scene_detection}
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <DataTable
          title={t.experiments.yoloPerBrand}
          rows={data.yolo_per_brand}
        />
        <DataTable
          title={t.experiments.owlv2PerBrand}
          rows={data.owlv2_task11_per_brand}
        />
      </div>

      <DataTable
        title={t.experiments.resnetTitle}
        subtitle={t.experiments.resnetSub}
        badge="CROP CLASSIFICATION ONLY"
        rows={data.resnet18_classification}
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <DataTable
          title={t.experiments.colorTitle}
          rows={data.color_analysis_task03}
        />
        <DataTable
          title={t.experiments.bpTitle}
          rows={data.backprojection_task04}
        />
      </div>
    </div>
  );
}
