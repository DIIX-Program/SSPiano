"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Upload, Play, XCircle, Loader2, ExternalLink } from "lucide-react";
import {
  studioApi,
  DatasetItem,
  InferenceJob,
  ProfileInfo,
  imageUrl,
} from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { Badge, Button, Card, EmptyState } from "@/components/ui";
import { useToast } from "@/components/ToastProvider";

export default function DetectionLabPage() {
  const { t } = useI18n();
  const { pushToast } = useToast();
  const [profiles, setProfiles] = useState<ProfileInfo[]>([]);
  const [selectedProfile, setSelectedProfile] = useState("yolo_task12");
  const [confThreshold, setConfThreshold] = useState(0.25);

  const [imageSource, setImageSource] = useState<"dataset" | "upload">("dataset");
  const [datasetList, setDatasetList] = useState<DatasetItem[]>([]);
  const [uploads, setUploads] = useState<DatasetItem[]>([]);
  const [selectedFile, setSelectedFile] = useState<{
    filename: string;
    split: string;
  } | null>(null);

  const [jobs, setJobs] = useState<InferenceJob[]>([]);
  const [activeJob, setActiveJob] = useState<InferenceJob | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [imgDim, setImgDim] = useState<{ w: number; h: number }>({ w: 1, h: 1 });

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      studioApi.profiles(),
      studioApi.dataset({ split: "test", page: 1, page_size: 60 }),
      studioApi.uploads(),
      studioApi.jobs(),
    ])
      .then(([p, ds, up, jb]) => {
        if (cancelled) return;
        setProfiles(p.profiles);
        setDatasetList(ds.items);
        setUploads(up.items);
        setJobs(jb.items);
        if (up.items.length > 0) {
          setImageSource("upload");
          setSelectedFile({ filename: up.items[0].filename, split: "UNASSIGNED" });
        } else if (ds.items.length > 0) {
          setSelectedFile({ filename: ds.items[0].filename, split: ds.items[0].split });
        }
      })
      .catch((e) =>
        pushToast(e instanceof Error ? e.message : "Failed to load Detection Lab", "error")
      );
    return () => {
      cancelled = true;
    };
  }, [pushToast]);

  useEffect(() => {
    if (!activeJob || !["queued", "running"].includes(activeJob.status.toLowerCase())) return;
    const timer = setInterval(async () => {
      try {
        const updated = await studioApi.jobDetail(activeJob.job_id);
        setActiveJob(updated);
        if (!["queued", "running"].includes(updated.status.toLowerCase())) {
          const jb = await studioApi.jobs();
          setJobs(jb.items);
        }
      } catch {
        // ignore transient poll errors
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [activeJob]);

  const uploadSingleFile = async (file: File) => {
    try {
      const uploaded = await studioApi.uploadImage(file);
      setUploads((prev) => [uploaded, ...prev]);
      setImageSource("upload");
      setSelectedFile({ filename: uploaded.filename, split: "UNASSIGNED" });
      setActiveJob(null);
      pushToast(`Uploaded ${uploaded.filename} (UNASSIGNED)`, "success");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Upload failed", "error");
    }
  };

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) await uploadSingleFile(file);
  };

  const handleRun = async () => {
    if (!selectedFile) return;
    setSubmitting(true);
    try {
      const job = await studioApi.submitJob({
        profile_id: selectedProfile,
        image_source: imageSource,
        filename: selectedFile.filename,
        split: selectedFile.split,
        conf_threshold: confThreshold,
      });
      setActiveJob(job);
      setJobs((prev) => [job, ...prev]);
      pushToast(`Queued ${job.job_id} (${selectedProfile})`, "info");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Job submission failed", "error");
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async (jobId: string) => {
    await studioApi.cancelJob(jobId);
    const jb = await studioApi.jobs();
    setJobs(jb.items);
    if (activeJob?.job_id === jobId) {
      setActiveJob(await studioApi.jobDetail(jobId));
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold tracking-tight">{t.detection.title}</h1>
        <p className="text-xs text-[var(--text-secondary)]">{t.detection.subtitle}</p>
      </div>

      {/* Prominent External Upload Dropzone */}
      <Card
        className={`border-dashed p-5 transition-colors ${
          dragOver
            ? "border-[var(--accent-orange)] bg-[var(--accent-orange-soft)]"
            : "border-[var(--border-strong)]"
        }`}
      >
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={async (e) => {
            e.preventDefault();
            setDragOver(false);
            const f = e.dataTransfer.files?.[0];
            if (f) await uploadSingleFile(f);
          }}
          className="flex flex-wrap items-center justify-between gap-4"
        >
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-[var(--accent-orange-soft)] text-[var(--accent-orange)]">
              <Upload className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-semibold">{t.detection.uploadTitle}</p>
              <p className="text-[11px] text-[var(--text-secondary)]">
                {t.detection.uploadHint}
              </p>
            </div>
          </div>

          <label className="inline-flex h-8 items-center gap-1.5 rounded-md bg-[var(--accent-orange)] px-3.5 text-xs font-medium text-white hover:bg-[var(--accent-orange-hover)] cursor-pointer">
            <Upload className="h-3.5 w-3.5" /> {t.detection.chooseFile}
            <input
              type="file"
              accept="image/*"
              onChange={handleUpload}
              className="hidden"
            />
          </label>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Controls */}
        <Card className="lg:col-span-4 space-y-4 p-4">
          <div className="space-y-1.5">
            <label className="text-xs font-semibold">{t.detection.modelProfile}</label>
            <select
              value={selectedProfile}
              onChange={(e) => setSelectedProfile(e.target.value)}
              className="h-8 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 text-xs"
            >
              {profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name} ({p.type})
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-semibold">
              {t.detection.threshold} ({confThreshold.toFixed(2)})
            </label>
            <input
              type="range"
              min="0.05"
              max="0.90"
              step="0.05"
              value={confThreshold}
              onChange={(e) => setConfThreshold(Number(e.target.value))}
              className="w-full accent-[var(--accent-orange)]"
            />
          </div>

          <div className="space-y-2 border-t border-[var(--border-subtle)] pt-3">
            <label className="text-xs font-semibold">{t.detection.inputSource}</label>

            <div className="flex gap-2 text-xs">
              <button
                type="button"
                onClick={() => {
                  setImageSource("upload");
                  if (uploads.length > 0) {
                    setSelectedFile({
                      filename: uploads[0].filename,
                      split: "UNASSIGNED",
                    });
                  }
                }}
                className={`flex-1 rounded py-1.5 text-xs cursor-pointer ${
                  imageSource === "upload"
                    ? "bg-[var(--accent-orange-soft)] text-[var(--accent-orange)] border border-orange-500/30 font-medium"
                    : "border border-[var(--border-subtle)]"
                }`}
              >
                {t.detection.externalUploads} ({uploads.length})
              </button>
              <button
                type="button"
                onClick={() => {
                  setImageSource("dataset");
                  if (datasetList.length > 0) {
                    setSelectedFile({
                      filename: datasetList[0].filename,
                      split: datasetList[0].split,
                    });
                  }
                }}
                className={`flex-1 rounded py-1.5 text-xs cursor-pointer ${
                  imageSource === "dataset"
                    ? "bg-[var(--accent-orange-soft)] text-[var(--accent-orange)] border border-orange-500/30 font-medium"
                    : "border border-[var(--border-subtle)]"
                }`}
              >
                {t.detection.testSplit} ({datasetList.length})
              </button>
            </div>

            <select
              value={selectedFile ? `${selectedFile.split}::${selectedFile.filename}` : ""}
              onChange={(e) => {
                const [sp, fn] = e.target.value.split("::");
                if (sp && fn) setSelectedFile({ split: sp, filename: fn });
              }}
              className="h-8 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 font-mono text-xs"
            >
              {(imageSource === "dataset" ? datasetList : uploads).map((item) => (
                <option
                  key={`${item.split}-${item.filename}`}
                  value={`${item.split}::${item.filename}`}
                >
                  [{item.split}] {item.filename}
                </option>
              ))}
            </select>
          </div>

          <Button
            variant="primary"
            className="w-full"
            disabled={!selectedFile || submitting}
            onClick={handleRun}
          >
            {submitting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            {t.detection.runBtn}
          </Button>
        </Card>

        {/* Preview & Active Job */}
        <Card className="lg:col-span-8 p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold">{t.detection.liveResult}</h2>
            <div className="flex items-center gap-2">
              {selectedFile && (
                <Link
                  href={`/review?split=${encodeURIComponent(selectedFile.split)}&filename=${encodeURIComponent(selectedFile.filename)}`}
                  className="inline-flex h-7 items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2.5 text-[11px] hover:border-[var(--border-strong)]"
                >
                  {t.detection.openInReview} <ExternalLink className="h-3 w-3" />
                </Link>
              )}
              {activeJob && (
                <Badge
                  tone={
                    activeJob.status.toLowerCase() === "completed"
                      ? "green"
                      : activeJob.status.toLowerCase() === "failed"
                      ? "red"
                      : "orange"
                  }
                >
                  {activeJob.status.toUpperCase()}
                </Badge>
              )}
              {activeJob && ["queued", "running"].includes(activeJob.status.toLowerCase()) && (
                <Button size="sm" variant="danger" onClick={() => handleCancel(activeJob.job_id)}>
                  <XCircle className="h-3.5 w-3.5" /> {t.detection.cancelBtn}
                </Button>
              )}
            </div>
          </div>

          {!selectedFile ? (
            <EmptyState
              title={t.detection.noImage}
              description={t.detection.noImageDesc}
            />
          ) : (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="rounded border border-[var(--border-subtle)] bg-[#0c0c0e] p-2 flex items-center justify-center min-h-[260px]">
                <div className="relative inline-block">
                  <img
                    src={imageUrl(selectedFile.split, selectedFile.filename)}
                    alt={selectedFile.filename}
                    onLoad={(e) =>
                      setImgDim({
                        w: e.currentTarget.naturalWidth || 1,
                        h: e.currentTarget.naturalHeight || 1,
                      })
                    }
                    className="max-h-[340px] block"
                  />
                  {activeJob?.predictions?.map((p, idx) => {
                    const boxStyle =
                      Array.isArray(p.bbox_xyxy) && p.bbox_xyxy.length === 4
                        ? {
                            left: `${(p.bbox_xyxy[0] / imgDim.w) * 100}%`,
                            top: `${(p.bbox_xyxy[1] / imgDim.h) * 100}%`,
                            width: `${((p.bbox_xyxy[2] - p.bbox_xyxy[0]) / imgDim.w) * 100}%`,
                            height: `${((p.bbox_xyxy[3] - p.bbox_xyxy[1]) / imgDim.h) * 100}%`,
                          }
                        : {
                            left: `${((p.x_center ?? 0) - (p.width ?? 0) / 2) * 100}%`,
                            top: `${((p.y_center ?? 0) - (p.height ?? 0) / 2) * 100}%`,
                            width: `${(p.width ?? 0) * 100}%`,
                            height: `${(p.height ?? 0) * 100}%`,
                          };
                    return (
                      <div
                        key={idx}
                        style={boxStyle}
                        className="pointer-events-none absolute border-2 border-[#ef4444]"
                      >
                        <span className="absolute -top-5 left-0 whitespace-nowrap rounded bg-[#ef4444] px-1 py-0.5 font-mono text-[10px] font-semibold text-white">
                          {p.brand} {p.score !== undefined ? p.score.toFixed(2) : ""}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-xs font-semibold">{t.detection.predictedBoxes}</div>
                {!activeJob ? (
                  <p className="text-xs text-[var(--text-secondary)]">
                    {t.detection.submitHint}
                  </p>
                ) : activeJob.status.toLowerCase() === "failed" ? (
                  <p className="text-xs text-red-500">{activeJob.error}</p>
                ) : activeJob.predictions && activeJob.predictions.length > 0 ? (
                  <div className="space-y-1.5">
                    {activeJob.predictions.map((p, i) => (
                      <div
                        key={i}
                        className="rounded border border-red-500/30 bg-red-500/5 p-2 font-mono text-[11px]"
                      >
                        <div className="flex justify-between font-semibold">
                          <span>{p.brand}</span>
                          <span>{p.score !== undefined ? p.score.toFixed(3) : "-"}</span>
                        </div>
                        <div className="text-[10px] text-[var(--text-secondary)]">
                          {Array.isArray(p.bbox_xyxy)
                            ? `xyxy: ${p.bbox_xyxy.map((v) => v.toFixed(1)).join(", ")}`
                            : `xywh: ${(p.x_center ?? 0).toFixed(3)}, ${(p.y_center ?? 0).toFixed(3)}, ${(p.width ?? 0).toFixed(3)}, ${(p.height ?? 0).toFixed(3)}`}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs text-[var(--text-secondary)]">
                    {activeJob.status.toLowerCase() === "completed"
                      ? t.detection.zeroDetections
                      : `${activeJob.status}...`}
                  </p>
                )}
                {activeJob?.runtime_ms != null && (
                  <p className="font-mono text-[11px] text-[var(--text-muted)]">
                    Runtime: {activeJob.runtime_ms} ms
                  </p>
                )}
              </div>
            </div>
          )}
        </Card>
      </div>

      {/* Job Queue Table */}
      <Card className="p-4">
        <h2 className="mb-3 text-sm font-semibold">{t.detection.jobHistory}</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]">
                <th className="py-2 pr-3 font-medium">Job ID</th>
                <th className="py-2 px-2 font-medium">Profile</th>
                <th className="py-2 px-2 font-medium">Image</th>
                <th className="py-2 px-2 font-medium">Status</th>
                <th className="py-2 px-2 font-medium font-mono">Detections</th>
                <th className="py-2 px-2 font-medium font-mono">Runtime (ms)</th>
              </tr>
            </thead>
            <tbody>
              {jobs.map((j) => (
                <tr
                  key={j.job_id}
                  onClick={() => {
                    setActiveJob(j);
                    setSelectedFile({ filename: j.filename, split: j.split });
                    setImageSource(j.split === "UNASSIGNED" ? "upload" : "dataset");
                  }}
                  className="border-b border-[var(--border-subtle)]/60 hover:bg-[var(--bg-surface-2)] cursor-pointer"
                >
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
                  <td className="py-2 px-2 font-mono">{j.predictions?.length ?? 0}</td>
                  <td className="py-2 px-2 font-mono">{j.runtime_ms ?? "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
