"use client";

import React, { useEffect, useState } from "react";
import { Crosshair, Loader2 } from "lucide-react";
import {
  studioApi,
  DatasetItem,
  OrbInspectResult,
  TemplateItem,
} from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { Badge, Button, Card } from "@/components/ui";
import { useToast } from "@/components/ToastProvider";

export default function OrbInspectorPage() {
  const { t } = useI18n();
  const { pushToast } = useToast();
  const [templates, setTemplates] = useState<TemplateItem[]>([]);
  const [scenes, setScenes] = useState<DatasetItem[]>([]);

  const [templateFile, setTemplateFile] = useState("");
  const [sceneKey, setSceneKey] = useState("");
  const [nfeatures, setNfeatures] = useState(1500);
  const [ratioThreshold, setRatioThreshold] = useState(0.75);
  const [minMatches, setMinMatches] = useState(6);
  const [minInliers, setMinInliers] = useState(5);
  const [selfMatch, setSelfMatch] = useState(false);

  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<OrbInspectResult | null>(null);

  useEffect(() => {
    Promise.all([
      studioApi.templates(),
      studioApi.dataset({ split: "test", page: 1, page_size: 60 }),
    ]).then(([t, s]) => {
      setTemplates(t.items);
      setScenes(s.items);
      if (t.items.length > 0) setTemplateFile(t.items[0].filename);
      if (s.items.length > 0) {
        setSceneKey(`${s.items[0].split}::${s.items[0].filename}`);
      }
    });
  }, []);

  const handleRun = async () => {
    if (!templateFile) return;
    const [sp, fn] = sceneKey.split("::");
    setRunning(true);
    try {
      const res = await studioApi.inspectOrb({
        template_filename: templateFile,
        scene_split: sp || "test",
        scene_filename: fn || "",
        nfeatures,
        ratio_threshold: ratioThreshold,
        min_matches: minMatches,
        min_inliers: minInliers,
        self_match_sanity: selfMatch,
      });
      setResult(res);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "ORB inspection failed", "error");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold tracking-tight">
          {t.orb.title}
        </h1>
        <p className="text-xs text-[var(--text-secondary)]">
          {t.orb.subtitle}
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-4 space-y-4 p-4">
          <div className="space-y-1">
            <label className="text-xs font-semibold">{t.orb.refTemplate}</label>
            <select
              value={templateFile}
              onChange={(e) => setTemplateFile(e.target.value)}
              className="h-8 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 font-mono text-xs"
            >
              {templates.map((t) => (
                <option key={t.filename} value={t.filename}>
                  [{t.brand}] {t.filename}
                </option>
              ))}
            </select>
          </div>

          <label className="flex items-center gap-2 text-xs cursor-pointer">
            <input
              type="checkbox"
              checked={selfMatch}
              onChange={(e) => setSelfMatch(e.target.checked)}
            />
            <span>{t.orb.selfMatch}</span>
          </label>

          {!selfMatch && (
            <div className="space-y-1">
              <label className="text-xs font-semibold">{t.orb.targetScene}</label>
              <select
                value={sceneKey}
                onChange={(e) => setSceneKey(e.target.value)}
                className="h-8 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 font-mono text-xs"
              >
                {scenes.map((s) => (
                  <option
                    key={`${s.split}-${s.filename}`}
                    value={`${s.split}::${s.filename}`}
                  >
                    [{s.split}] {s.filename} ({s.brands.join(", ") || "NEG"})
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="text-[11px] text-[var(--text-secondary)]">
                ORB nfeatures
              </label>
              <input
                type="number"
                value={nfeatures}
                onChange={(e) => setNfeatures(Number(e.target.value))}
                className="mt-1 h-7 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 font-mono"
              />
            </div>
            <div>
              <label className="text-[11px] text-[var(--text-secondary)]">
                Lowe Ratio
              </label>
              <input
                type="number"
                step="0.05"
                value={ratioThreshold}
                onChange={(e) => setRatioThreshold(Number(e.target.value))}
                className="mt-1 h-7 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 font-mono"
              />
            </div>
            <div>
              <label className="text-[11px] text-[var(--text-secondary)]">
                Min Matches
              </label>
              <input
                type="number"
                value={minMatches}
                onChange={(e) => setMinMatches(Number(e.target.value))}
                className="mt-1 h-7 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 font-mono"
              />
            </div>
            <div>
              <label className="text-[11px] text-[var(--text-secondary)]">
                Min RANSAC Inliers
              </label>
              <input
                type="number"
                value={minInliers}
                onChange={(e) => setMinInliers(Number(e.target.value))}
                className="mt-1 h-7 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 font-mono"
              />
            </div>
          </div>

          <Button
            variant="primary"
            className="w-full"
            disabled={running}
            onClick={handleRun}
          >
            {running ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Crosshair className="h-3.5 w-3.5" />
            )}
            {t.orb.runBtn}
          </Button>
        </Card>

        <Card className="lg:col-span-8 p-4 space-y-4">
          {!result ? (
            <p className="py-12 text-center text-xs text-[var(--text-secondary)]">
              {t.orb.emptyHint}
            </p>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Badge tone={result.accepted ? "green" : "amber"}>
                    {result.accepted ? "HOMOGRAPHY ACCEPTED" : `REJECTED: ${result.rejection_reason}`}
                  </Badge>
                  <span className="font-mono text-xs text-[var(--text-muted)]">
                    {result.runtime_ms} ms
                  </span>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 font-mono text-xs">
                <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] p-2.5">
                  <div className="text-[10px] text-[var(--text-muted)]">Ref Keypoints</div>
                  <div className="text-sm font-semibold">{result.ref_keypoints}</div>
                </div>
                <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] p-2.5">
                  <div className="text-[10px] text-[var(--text-muted)]">Scene Keypoints</div>
                  <div className="text-sm font-semibold">{result.scene_keypoints}</div>
                </div>
                <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] p-2.5">
                  <div className="text-[10px] text-[var(--text-muted)]">Ratio Matches</div>
                  <div className="text-sm font-semibold">
                    {result.good_matches} / {result.knn_matches}
                  </div>
                </div>
                <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] p-2.5">
                  <div className="text-[10px] text-[var(--text-muted)]">RANSAC Inliers</div>
                  <div className="text-sm font-semibold">{result.ransac_inliers}</div>
                </div>
              </div>

              {result.visualization_data_url && (
                <div className="rounded border border-[var(--border-subtle)] bg-[#0c0c0e] p-2 flex justify-center">
                  <img
                    src={result.visualization_data_url}
                    alt="ORB Matches"
                    className="max-h-[420px] object-contain"
                  />
                </div>
              )}
            </>
          )}
        </Card>
      </div>
    </div>
  );
}
