"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import {
  ArrowRight,
  Cpu,
  Database,
  Inbox,
  Layers,
  Sparkles,
  CheckCircle2,
} from "lucide-react";
import { studioApi, InferenceJob, QueueItem } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { Badge, Card, Skeleton } from "@/components/ui";

export default function OverviewPage() {
  const { t } = useI18n();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<{
    dataset: {
      total_images: number;
      total_boxes: number;
      negative_images: number;
      splits: Record<string, number>;
    };
    queue: { total: number; open: number; preview: QueueItem[] };
    recent_jobs: InferenceJob[];
    experiment_summary: Record<string, unknown>[];
    system: Record<string, unknown>;
  } | null>(null);

  useEffect(() => {
    studioApi
      .overview()
      .then((res) => setData(res))
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load"))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[0, 1, 2, 3].map((i) => (
            <Skeleton key={i} className="h-24" />
          ))}
        </div>
        <Skeleton className="h-64" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <Card className="p-6 text-xs text-red-500">
        Unable to connect to SSPiano Studio backend: {error ?? "Unknown error"}
      </Card>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">
            {t.overview.title}
          </h1>
          <p className="text-xs text-[var(--text-secondary)]">
            {t.overview.subtitle}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Link
            href="/review"
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-3 text-xs font-medium hover:border-[var(--border-strong)]"
          >
            {t.overview.openReview} <ArrowRight className="h-3.5 w-3.5" />
          </Link>
          <Link
            href="/detection"
            className="inline-flex h-8 items-center gap-1.5 rounded-md bg-[var(--accent-orange)] px-3 text-xs font-medium text-white hover:bg-[var(--accent-orange-hover)]"
          >
            <Sparkles className="h-3.5 w-3.5" /> {t.overview.runDetection}
          </Link>
        </div>
      </div>

      {/* KPI Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
            <span>{t.overview.sceneDataset}</span>
            <Database className="h-4 w-4 text-[var(--accent-orange)]" />
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold">
            {data.dataset.total_images}
          </div>
          <div className="mt-1 text-[11px] text-[var(--text-muted)] font-mono">
            T:{data.dataset.splits.train ?? 0} / V:{data.dataset.splits.val ?? 0} / Te:{data.dataset.splits.test ?? 0}
          </div>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
            <span>{t.overview.gtBoxes}</span>
            <Layers className="h-4 w-4 text-emerald-500" />
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold">
            {data.dataset.total_boxes}
          </div>
          <div className="mt-1 text-[11px] text-[var(--text-muted)] font-mono">
            {t.overview.negatives}: {data.dataset.negative_images} · {t.overview.readOnly}
          </div>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
            <span>{t.overview.openQueue}</span>
            <Inbox className="h-4 w-4 text-amber-500" />
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold">
            {data.queue.open}
          </div>
          <div className="mt-1 text-[11px] text-[var(--text-muted)]">
            {t.overview.totalTracked}: {data.queue.total}
          </div>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
            <span>{t.overview.computeDevice}</span>
            <Cpu className="h-4 w-4 text-cyan-500" />
          </div>
          <div className="mt-2 truncate font-mono text-sm font-semibold">
            {String(data.system.gpu_name ?? "CPU")}
          </div>
          <div className="mt-1 text-[11px] text-[var(--text-muted)] font-mono">
            CUDA: {data.system.cuda_available ? "Active" : "CPU Mode"} · Torch {String(data.system.torch_version ?? "")}
          </div>
        </Card>
      </div>

      {/* Main Content Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-2 p-4">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold">{t.overview.benchmarkTitle}</h2>
            <Link href="/experiments" className="text-xs text-[var(--accent-orange)] hover:underline">
              {t.overview.fullExperiments}
            </Link>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]">
                  <th className="py-2 pr-3 font-medium">Method</th>
                  <th className="py-2 px-2 font-medium font-mono">Precision</th>
                  <th className="py-2 px-2 font-medium font-mono">Recall</th>
                  <th className="py-2 px-2 font-medium font-mono">Micro F1</th>
                  <th className="py-2 px-2 font-medium font-mono">Macro F1</th>
                  <th className="py-2 px-2 font-medium font-mono">mAP50</th>
                  <th className="py-2 px-2 font-medium font-mono">ms/img</th>
                </tr>
              </thead>
              <tbody>
                {data.experiment_summary.map((row, idx) => {
                  const fmtPct = (v: unknown) => {
                    const num = Number(v);
                    if (v === "" || v === undefined || Number.isNaN(num)) return "-";
                    return `${(num * 100).toFixed(1)}%`;
                  };
                  return (
                    <tr
                      key={idx}
                      className="border-b border-[var(--border-subtle)]/60 last:border-0"
                    >
                      <td className="py-2 pr-3 font-medium">{String(row.method ?? "")}</td>
                      <td className="py-2 px-2 font-mono">{fmtPct(row.micro_precision ?? row.precision)}</td>
                      <td className="py-2 px-2 font-mono">{fmtPct(row.micro_recall ?? row.recall)}</td>
                      <td className="py-2 px-2 font-mono font-semibold text-[var(--accent-orange)]">
                        {fmtPct(row.micro_f1)}
                      </td>
                      <td className="py-2 px-2 font-mono">{fmtPct(row.macro_f1)}</td>
                      <td className="py-2 px-2 font-mono">
                        {row.mAP50 && row.mAP50 !== "N/A" ? fmtPct(row.mAP50) : "N/A"}
                      </td>
                      <td className="py-2 px-2 font-mono">{String(row.mean_ms ?? "-")}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="p-4">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold">{t.overview.priorityQueue}</h2>
            <Link href="/queue" className="text-xs text-[var(--accent-orange)] hover:underline">
              {t.overview.viewAll}
            </Link>
          </div>
          {data.queue.preview.length === 0 ? (
            <div className="flex items-center gap-2 py-6 text-xs text-[var(--text-secondary)]">
              <CheckCircle2 className="h-4 w-4 text-emerald-500" />
              {t.overview.allResolved}
            </div>
          ) : (
            <div className="space-y-2">
              {data.queue.preview.map((q) => (
                <Link
                  key={q.filename}
                  href={`/review?split=${encodeURIComponent(q.split)}&filename=${encodeURIComponent(q.filename)}`}
                  className="block rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] p-2.5 hover:border-[var(--border-strong)]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-xs font-medium">
                      {q.filename}
                    </span>
                    <Badge tone={q.priority === "HIGH" ? "red" : "amber"}>
                      {q.priority}
                    </Badge>
                  </div>
                  <p className="mt-1 line-clamp-2 text-[11px] text-[var(--text-secondary)]">
                    {q.reason}
                  </p>
                </Link>
              ))}
            </div>
          )}
        </Card>
      </div>

      {/* Recent Jobs */}
      <Card className="p-4">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold">{t.overview.recentJobs}</h2>
          <Link href="/detection" className="text-xs text-[var(--accent-orange)] hover:underline">
            {t.overview.detectionLab}
          </Link>
        </div>
        {data.recent_jobs.length === 0 ? (
          <p className="py-4 text-xs text-[var(--text-secondary)]">
            {t.overview.noJobs}
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]">
                  <th className="py-2 pr-3 font-medium">Job ID</th>
                  <th className="py-2 px-2 font-medium">Profile</th>
                  <th className="py-2 px-2 font-medium">Image</th>
                  <th className="py-2 px-2 font-medium">Status</th>
                  <th className="py-2 px-2 font-medium font-mono">Runtime (ms)</th>
                </tr>
              </thead>
              <tbody>
                {data.recent_jobs.map((j) => (
                  <tr key={j.job_id} className="border-b border-[var(--border-subtle)]/60">
                    <td className="py-2 pr-3 font-mono">{j.job_id}</td>
                    <td className="py-2 px-2 font-mono">{j.profile_id}</td>
                    <td className="py-2 px-2 font-mono">{j.filename}</td>
                    <td className="py-2 px-2">
                      <Badge
                        tone={
                          j.status.toLowerCase() === "completed"
                            ? "green"
                            : j.status.toLowerCase() === "failed"
                            ? "red"
                            : "orange"
                        }
                      >
                        {j.status.toUpperCase()}
                      </Badge>
                    </td>
                    <td className="py-2 px-2 font-mono">{j.runtime_ms ?? "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
