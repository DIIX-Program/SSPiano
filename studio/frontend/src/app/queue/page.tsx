"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { CheckCircle2, XCircle, ExternalLink } from "lucide-react";
import { studioApi, QueueItem, imageUrl } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { Badge, Button, Card, Skeleton } from "@/components/ui";
import { useToast } from "@/components/ToastProvider";

export default function QueuePage() {
  const { t } = useI18n();
  const { pushToast } = useToast();
  const [loading, setLoading] = useState(true);
  const [items, setItems] = useState<QueueItem[]>([]);

  const load = () => {
    studioApi
      .queue()
      .then((res) => setItems(res.items))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    let cancelled = false;
    studioApi
      .queue()
      .then((res) => {
        if (!cancelled) setItems(res.items);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const updateStatus = async (filename: string, status: string) => {
    await studioApi.updateQueueStatus(filename, status);
    pushToast(`Marked ${filename} as ${status}`, "success");
    load();
  };

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-lg font-semibold tracking-tight">{t.queue.title}</h1>
        <p className="text-xs text-[var(--text-secondary)]">
          {t.queue.subtitle}
        </p>
      </div>

      {loading ? (
        <div className="space-y-3">
          <Skeleton className="h-20" />
          <Skeleton className="h-20" />
        </div>
      ) : (
        <div className="space-y-3">
          {items.map((item) => (
            <Card
              key={item.filename}
              className="flex flex-wrap items-center justify-between gap-4 p-3.5"
            >
              <div className="flex items-center gap-3 min-w-0">
                <img
                  src={imageUrl(item.split, item.filename, 160)}
                  alt={item.filename}
                  className="h-14 w-20 rounded border border-[var(--border-subtle)] object-cover shrink-0"
                />
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-xs font-semibold">
                      {item.filename}
                    </span>
                    <Badge tone="neutral">{item.split}</Badge>
                    <Badge tone={item.priority === "HIGH" ? "red" : "amber"}>
                      {item.priority}
                    </Badge>
                    <Badge
                      tone={
                        item.status === "RESOLVED"
                          ? "green"
                          : item.status === "DISMISSED"
                          ? "neutral"
                          : "orange"
                      }
                    >
                      {item.status}
                    </Badge>
                  </div>
                  <p className="text-xs text-[var(--text-secondary)]">{item.reason}</p>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <Link
                  href={`/review?split=${encodeURIComponent(item.split)}&filename=${encodeURIComponent(item.filename)}`}
                  className="inline-flex h-7 items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2.5 text-xs font-medium hover:border-[var(--border-strong)]"
                >
                  {t.queue.openStudio} <ExternalLink className="h-3 w-3" />
                </Link>
                {item.status === "OPEN" && (
                  <>
                    <Button
                      size="sm"
                      onClick={() => updateStatus(item.filename, "RESOLVED")}
                    >
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" /> {t.queue.resolve}
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => updateStatus(item.filename, "DISMISSED")}
                    >
                      <XCircle className="h-3.5 w-3.5" /> {t.queue.dismiss}
                    </Button>
                  </>
                )}
              </div>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
