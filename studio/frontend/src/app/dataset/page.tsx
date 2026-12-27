"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { LayoutGrid, List, Search, ChevronLeft, ChevronRight, Upload } from "lucide-react";
import {
  studioApi,
  DatasetItem,
  TemplateItem,
  imageUrl,
  templateImageUrl,
} from "@/lib/api";
import { BRANDS } from "@/lib/constants";
import { useI18n } from "@/lib/i18n";
import { Badge, Button, Card, EmptyState, Skeleton } from "@/components/ui";
import { useToast } from "@/components/ToastProvider";

export default function DatasetPage() {
  const { t } = useI18n();
  const { pushToast } = useToast();

  const [tab, setTab] = useState<"scenes" | "templates" | "uploads">("scenes");
  const [viewMode, setViewMode] = useState<"grid" | "table">("grid");
  const [split, setSplit] = useState("ALL");
  const [brand, setBrand] = useState("ALL");
  const [negFilter, setNegFilter] = useState("ALL");
  const [reviewFilter, setReviewFilter] = useState("ALL");
  const [q, setQ] = useState("");
  const [page, setPage] = useState(1);
  const [refreshSeq, setRefreshSeq] = useState(0);
  const pageSize = 24;

  const [loadedKey, setLoadedKey] = useState("");
  const currentKey = `${tab}|${split}|${brand}|${negFilter}|${reviewFilter}|${q}|${page}|${refreshSeq}`;
  const loading = loadedKey !== currentKey;

  const [total, setTotal] = useState(0);
  const [items, setItems] = useState<DatasetItem[]>([]);
  const [templates, setTemplates] = useState<TemplateItem[]>([]);
  const [uploads, setUploads] = useState<DatasetItem[]>([]);

  useEffect(() => {
    let cancelled = false;
    const key = currentKey;
    if (tab === "scenes") {
      studioApi
        .dataset({
          split,
          brand,
          is_negative:
            negFilter === "NEG" ? true : negFilter === "POS" ? false : undefined,
          review_status: reviewFilter,
          q,
          page,
          page_size: pageSize,
        })
        .then((res) => {
          if (cancelled) return;
          setItems(res.items);
          setTotal(res.total);
          setLoadedKey(key);
        })
        .catch(() => {
          if (!cancelled) setLoadedKey(key);
        });
    } else if (tab === "templates") {
      studioApi
        .templates(brand)
        .then((res) => {
          if (cancelled) return;
          setTemplates(res.items);
          setTotal(res.total);
          setLoadedKey(key);
        })
        .catch(() => {
          if (!cancelled) setLoadedKey(key);
        });
    } else {
      studioApi
        .uploads()
        .then((res) => {
          if (cancelled) return;
          setUploads(res.items);
          setTotal(res.items.length);
          setLoadedKey(key);
        })
        .catch(() => {
          if (!cancelled) setLoadedKey(key);
        });
    }
    return () => {
      cancelled = true;
    };
  }, [tab, split, brand, negFilter, reviewFilter, q, page, currentKey]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const up = await studioApi.uploadImage(file);
      pushToast(`Uploaded ${up.filename} (UNASSIGNED)`, "success");
      setTab("uploads");
      setRefreshSeq((s) => s + 1);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Upload failed", "error");
    }
  };

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">{t.dataset.title}</h1>
          <p className="text-xs text-[var(--text-secondary)]">{t.dataset.subtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex h-8 items-center gap-1.5 rounded-md bg-[var(--accent-orange)] px-3 text-xs font-medium text-white hover:bg-[var(--accent-orange-hover)] cursor-pointer">
            <Upload className="h-3.5 w-3.5" /> {t.dataset.uploadBtn}
            <input type="file" accept="image/*" onChange={handleUpload} className="hidden" />
          </label>

          <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] p-0.5">
            <button
              type="button"
              onClick={() => {
                setTab("scenes");
                setPage(1);
              }}
              className={`rounded px-2.5 py-1 text-xs font-medium cursor-pointer ${
                tab === "scenes"
                  ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-sm"
                  : "text-[var(--text-secondary)]"
              }`}
            >
              {t.dataset.sceneImages}
            </button>
            <button
              type="button"
              onClick={() => {
                setTab("templates");
                setPage(1);
              }}
              className={`rounded px-2.5 py-1 text-xs font-medium cursor-pointer ${
                tab === "templates"
                  ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-sm"
                  : "text-[var(--text-secondary)]"
              }`}
            >
              {t.dataset.templates}
            </button>
            <button
              type="button"
              onClick={() => {
                setTab("uploads");
                setPage(1);
              }}
              className={`rounded px-2.5 py-1 text-xs font-medium cursor-pointer ${
                tab === "uploads"
                  ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-sm"
                  : "text-[var(--text-secondary)]"
              }`}
            >
              {t.dataset.uploads}
            </button>
          </div>

          {tab === "scenes" && (
            <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] p-0.5">
              <button
                type="button"
                onClick={() => setViewMode("grid")}
                className={`rounded p-1.5 cursor-pointer ${
                  viewMode === "grid"
                    ? "bg-[var(--bg-surface)] text-[var(--text-primary)]"
                    : "text-[var(--text-muted)]"
                }`}
                aria-label="Grid view"
              >
                <LayoutGrid className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setViewMode("table")}
                className={`rounded p-1.5 cursor-pointer ${
                  viewMode === "table"
                    ? "bg-[var(--bg-surface)] text-[var(--text-primary)]"
                    : "text-[var(--text-muted)]"
                }`}
                aria-label="Table view"
              >
                <List className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Filters */}
      {tab !== "uploads" && (
        <Card className="flex flex-wrap items-center gap-2.5 p-3">
          {tab === "scenes" && (
            <div className="relative flex-1 min-w-[200px]">
              <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--text-muted)]" />
              <input
                value={q}
                onChange={(e) => {
                  setQ(e.target.value);
                  setPage(1);
                }}
                placeholder={t.dataset.searchPlaceholder}
                className="h-7 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] pl-8 pr-3 text-xs outline-none focus:border-[var(--accent-orange)]"
              />
            </div>
          )}

          {tab === "scenes" && (
            <select
              value={split}
              onChange={(e) => {
                setSplit(e.target.value);
                setPage(1);
              }}
              className="h-7 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 text-xs"
            >
              <option value="ALL">{t.dataset.allSplits}</option>
              <option value="train">train</option>
              <option value="val">val</option>
              <option value="test">test</option>
            </select>
          )}

          <select
            value={brand}
            onChange={(e) => {
              setBrand(e.target.value);
              setPage(1);
            }}
            className="h-7 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 text-xs"
          >
            <option value="ALL">{t.dataset.allBrands}</option>
            {BRANDS.map((b) => (
              <option key={b} value={b}>
                {b}
              </option>
            ))}
          </select>

          {tab === "scenes" && (
            <>
              <select
                value={negFilter}
                onChange={(e) => {
                  setNegFilter(e.target.value);
                  setPage(1);
                }}
                className="h-7 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 text-xs"
              >
                <option value="ALL">{t.dataset.posAndNeg}</option>
                <option value="POS">{t.dataset.posOnly}</option>
                <option value="NEG">{t.dataset.negOnly}</option>
              </select>

              <select
                value={reviewFilter}
                onChange={(e) => {
                  setReviewFilter(e.target.value);
                  setPage(1);
                }}
                className="h-7 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 text-xs"
              >
                <option value="ALL">{t.dataset.allReview}</option>
                <option value="UNREVIEWED">UNREVIEWED</option>
                <option value="PENDING">PENDING</option>
                <option value="APPROVED">APPROVED</option>
                <option value="FLAGGED">FLAGGED</option>
                <option value="REJECTED">REJECTED</option>
              </select>
            </>
          )}

          <span className="ml-auto font-mono text-[11px] text-[var(--text-muted)]">
            {total}
          </span>
        </Card>
      )}

      {/* Content */}
      {loading ? (
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
          {Array.from({ length: 12 }).map((_, i) => (
            <Skeleton key={i} className="h-44" />
          ))}
        </div>
      ) : tab === "uploads" ? (
        uploads.length === 0 ? (
          <EmptyState
            title={t.dataset.noMatches}
            description={t.dataset.noMatchesDesc}
          />
        ) : (
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
            {uploads.map((item) => (
              <Link
                key={item.filename}
                href={`/review?split=UNASSIGNED&filename=${encodeURIComponent(item.filename)}`}
                className="group rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden hover:border-[var(--accent-orange)] transition-colors"
              >
                <div className="aspect-[4/3] bg-[var(--bg-surface-2)] overflow-hidden">
                  <img
                    src={imageUrl("UNASSIGNED", item.filename, 320)}
                    alt={item.filename}
                    className="h-full w-full object-cover"
                  />
                </div>
                <div className="p-2.5 space-y-1">
                  <Badge tone="orange">UNASSIGNED</Badge>
                  <p className="truncate font-mono text-[11px]">{item.filename}</p>
                </div>
              </Link>
            ))}
          </div>
        )
      ) : tab === "templates" ? (
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
          {templates.map((tItem) => (
            <Card key={tItem.filename} className="overflow-hidden">
              <div className="aspect-video bg-[var(--bg-surface-2)] flex items-center justify-center p-2">
                <img
                  src={templateImageUrl(tItem.filename, 320)}
                  alt={tItem.filename}
                  className="max-h-full max-w-full object-contain"
                />
              </div>
              <div className="p-2.5 space-y-1">
                <div className="flex items-center justify-between gap-1">
                  <Badge tone="orange">{tItem.brand}</Badge>
                  <span className="font-mono text-[10px] text-[var(--text-muted)]">
                    #{tItem.class_id}
                  </span>
                </div>
                <p className="truncate font-mono text-[11px] text-[var(--text-primary)]">
                  {tItem.filename}
                </p>
              </div>
            </Card>
          ))}
        </div>
      ) : items.length === 0 ? (
        <EmptyState
          title={t.dataset.noMatches}
          description={t.dataset.noMatchesDesc}
        />
      ) : viewMode === "grid" ? (
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
          {items.map((item) => (
            <Link
              key={`${item.split}-${item.filename}`}
              href={`/review?split=${encodeURIComponent(item.split)}&filename=${encodeURIComponent(item.filename)}`}
              className="group rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden hover:border-[var(--accent-orange)] transition-colors"
            >
              <div className="aspect-[4/3] bg-[var(--bg-surface-2)] overflow-hidden">
                <img
                  src={imageUrl(item.split, item.filename, 320)}
                  alt={item.filename}
                  className="h-full w-full object-cover group-hover:scale-[1.02] transition-transform"
                />
              </div>
              <div className="p-2.5 space-y-1.5">
                <div className="flex items-center justify-between gap-1">
                  <Badge tone="neutral">{item.split}</Badge>
                  {item.is_negative ? (
                    <Badge tone="amber">NEG</Badge>
                  ) : (
                    <Badge tone="green">{item.box_count} GT</Badge>
                  )}
                </div>
                <p className="truncate font-mono text-[11px]">{item.filename}</p>
                <p className="truncate text-[10px] text-[var(--text-muted)]">
                  {item.brands.length > 0 ? item.brands.join(", ") : item.source_type}
                </p>
              </div>
            </Link>
          ))}
        </div>
      ) : (
        <Card className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]">
                <th className="p-3 font-medium">Filename</th>
                <th className="p-3 font-medium">Split</th>
                <th className="p-3 font-medium">Brands</th>
                <th className="p-3 font-medium">Source Type</th>
                <th className="p-3 font-medium font-mono">Boxes</th>
                <th className="p-3 font-medium">Review</th>
                <th className="p-3 font-medium">Action</th>
              </tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <tr
                  key={`${item.split}-${item.filename}`}
                  className="border-b border-[var(--border-subtle)]/60"
                >
                  <td className="p-3 font-mono">{item.filename}</td>
                  <td className="p-3">{item.split}</td>
                  <td className="p-3">{item.brands.join(", ") || "Negative"}</td>
                  <td className="p-3 font-mono text-[11px] text-[var(--text-secondary)]">
                    {item.source_type}
                  </td>
                  <td className="p-3 font-mono">{item.box_count}</td>
                  <td className="p-3">
                    <Badge tone={item.review_status === "FLAGGED" ? "amber" : "neutral"}>
                      {item.review_status}
                    </Badge>
                  </td>
                  <td className="p-3">
                    <Link
                      href={`/review?split=${encodeURIComponent(item.split)}&filename=${encodeURIComponent(item.filename)}`}
                      className="text-[var(--accent-orange)] hover:underline"
                    >
                      {t.dataset.inspect}
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}

      {/* Pagination */}
      {tab === "scenes" && totalPages > 1 && (
        <div className="flex items-center justify-between pt-2">
          <span className="font-mono text-xs text-[var(--text-muted)]">
            {page} / {totalPages}
          </span>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
            >
              <ChevronLeft className="h-3.5 w-3.5" /> Prev
            </Button>
            <Button
              size="sm"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            >
              Next <ChevronRight className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
