"use client";

import React, { useEffect, useState } from "react";
import { Languages } from "lucide-react";
import { studioApi } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { Badge, Button, Card, Skeleton } from "@/components/ui";

export default function SettingsPage() {
  const { lang, setLang, t } = useI18n();
  const [info, setInfo] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    studioApi.settings().then((res) => setInfo(res));
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold tracking-tight">{t.settings.title}</h1>
        <p className="text-xs text-[var(--text-secondary)]">{t.settings.subtitle}</p>
      </div>

      {/* Language Switcher */}
      <Card className="p-4 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Languages className="h-4 w-4 text-[var(--accent-orange)]" />
            <div>
              <h2 className="text-sm font-semibold">{t.settings.languageTitle}</h2>
              <p className="text-xs text-[var(--text-secondary)]">
                {t.settings.languageDesc}
              </p>
            </div>
          </div>
          <Badge tone="orange">{lang === "vi" ? "Tiếng Việt" : "English"}</Badge>
        </div>

        <div className="flex flex-wrap gap-2 pt-1">
          <Button
            variant={lang === "vi" ? "primary" : "secondary"}
            onClick={() => setLang("vi")}
          >
            Tiếng Việt (VI)
          </Button>
          <Button
            variant={lang === "en" ? "primary" : "secondary"}
            onClick={() => setLang("en")}
          >
            English (EN)
          </Button>
        </div>
      </Card>

      {/* System Info */}
      {!info ? (
        <Skeleton className="h-56" />
      ) : (
        <Card className="p-4 space-y-2">
          <h2 className="text-sm font-semibold">{t.settings.systemTitle}</h2>
          <div className="divide-y divide-[var(--border-subtle)] text-xs">
            {Object.entries(info).map(([k, v]) => (
              <div
                key={k}
                className="flex flex-wrap items-center justify-between gap-2 py-2.5"
              >
                <span className="font-medium text-[var(--text-secondary)]">{k}</span>
                <span className="font-mono text-[var(--text-primary)] break-all">
                  {String(v)}
                </span>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
