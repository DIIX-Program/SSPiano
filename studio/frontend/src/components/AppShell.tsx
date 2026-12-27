"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  LayoutDashboard,
  Database,
  ScanSearch,
  Sparkles,
  BarChart3,
  Crosshair,
  Inbox,
  Settings,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Sun,
  Moon,
  Menu,
  X,
  Command,
} from "lucide-react";
import { studioApi } from "@/lib/api";
import { LanguageProvider, useI18n } from "@/lib/i18n";
import { ToastProvider } from "./ToastProvider";
import { cn } from "./ui";

function AppShellInner({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const { lang, setLang, t } = useI18n();

  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [dark, setDark] = useState(true);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [searchResults, setSearchResults] = useState<
    { kind: string; title: string; subtitle: string; href: string }[]
  >([]);
  const [backendOk, setBackendOk] = useState<boolean | null>(null);

  const navItems = [
    { href: "/", label: t.nav.overview, icon: LayoutDashboard },
    { href: "/dataset", label: t.nav.dataset, icon: Database },
    { href: "/review", label: t.nav.review, icon: ScanSearch },
    { href: "/detection", label: t.nav.detection, icon: Sparkles },
    { href: "/experiments", label: t.nav.experiments, icon: BarChart3 },
    { href: "/orb", label: t.nav.orb, icon: Crosshair },
    { href: "/queue", label: t.nav.queue, icon: Inbox },
    { href: "/settings", label: t.nav.settings, icon: Settings },
  ];

  useEffect(() => {
    const html = document.documentElement;
    if (dark) html.classList.add("dark");
    else html.classList.remove("dark");
  }, [dark]);

  useEffect(() => {
    studioApi
      .health()
      .then(() => setBackendOk(true))
      .catch(() => setBackendOk(false));
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (e.key === "Escape") {
        setPaletteOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    if (!paletteOpen) return;
    const timer = setTimeout(() => {
      if (!query.trim()) {
        setSearchResults([]);
        return;
      }
      studioApi
        .search(query.trim())
        .then((res) => {
          const items = [
            ...res.images.map((img) => ({
              kind: "Image",
              title: img.filename,
              subtitle: `${img.split} · ${img.brands.join(", ") || "Negative"}`,
              href: `/review?split=${encodeURIComponent(img.split)}&filename=${encodeURIComponent(img.filename)}`,
            })),
            ...res.brands.map((b) => ({
              kind: "Brand",
              title: b,
              subtitle: "Filter dataset by brand",
              href: `/dataset`,
            })),
          ];
          setSearchResults(items);
        })
        .catch(() => setSearchResults([]));
    }, 150);
    return () => clearTimeout(timer);
  }, [query, paletteOpen]);

  const currentNav = navItems.find((n) =>
    n.href === "/" ? pathname === "/" : pathname.startsWith(n.href)
  );

  const renderNavLinks = (isCollapsed: boolean) => (
    <nav className="flex flex-col gap-1 px-2 py-3">
      {navItems.map((item) => {
        const active =
          item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
        const Icon = item.icon;
        return (
          <Link
            key={item.href}
            href={item.href}
            onClick={() => setMobileOpen(false)}
            title={isCollapsed ? item.label : undefined}
            className={cn(
              "flex items-center gap-2.5 rounded-md px-2.5 py-2 text-xs font-medium transition-colors",
              active
                ? "bg-[var(--accent-orange-soft)] text-[var(--accent-orange)] border border-orange-500/25"
                : "text-[var(--text-secondary)] hover:bg-[var(--bg-surface-2)] hover:text-[var(--text-primary)] border border-transparent"
            )}
          >
            <Icon className="h-4 w-4 shrink-0" />
            {!isCollapsed && <span className="truncate">{item.label}</span>}
          </Link>
        );
      })}
    </nav>
  );

  return (
    <ToastProvider>
      <div className="flex min-h-screen bg-[var(--bg-app)] text-[var(--text-primary)]">
        {/* Desktop Sidebar */}
        <aside
          className={cn(
            "hidden md:flex flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] transition-all duration-150 shrink-0",
            collapsed ? "w-[58px]" : "w-[224px]"
          )}
        >
          <div className="flex h-12 items-center justify-between border-b border-[var(--border-subtle)] px-3">
            {!collapsed && (
              <Link href="/" className="flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-[var(--accent-orange)]" />
                <span className="text-xs font-semibold tracking-tight">
                  SSPiano Studio
                </span>
              </Link>
            )}
            <button
              type="button"
              onClick={() => setCollapsed((c) => !c)}
              aria-label={t.nav.toggleSidebar}
              className="rounded p-1 text-[var(--text-muted)] hover:bg-[var(--bg-surface-2)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              {collapsed ? (
                <PanelLeftOpen className="h-4 w-4" />
              ) : (
                <PanelLeftClose className="h-4 w-4" />
              )}
            </button>
          </div>
          <div className="flex-1 overflow-y-auto">{renderNavLinks(collapsed)}</div>
          <div className="border-t border-[var(--border-subtle)] px-3 py-2.5 text-[11px] text-[var(--text-muted)]">
            {!collapsed ? (
              <div className="flex items-center justify-between">
                <span>FastAPI</span>
                <span className="flex items-center gap-1.5 font-mono">
                  <span
                    className={cn(
                      "h-1.5 w-1.5 rounded-full",
                      backendOk === true
                        ? "bg-emerald-500"
                        : backendOk === false
                        ? "bg-red-500"
                        : "bg-zinc-500"
                    )}
                  />
                  {backendOk === true ? "ONLINE" : backendOk === false ? "OFFLINE" : "..."}
                </span>
              </div>
            ) : (
              <div className="flex justify-center">
                <span
                  className={cn(
                    "h-2 w-2 rounded-full",
                    backendOk ? "bg-emerald-500" : "bg-red-500"
                  )}
                />
              </div>
            )}
          </div>
        </aside>

        {/* Mobile Drawer */}
        {mobileOpen && (
          <div className="fixed inset-0 z-50 flex md:hidden">
            <div
              className="fixed inset-0 bg-black/60"
              onClick={() => setMobileOpen(false)}
            />
            <aside className="relative z-10 flex w-64 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)]">
              <div className="flex h-12 items-center justify-between border-b border-[var(--border-subtle)] px-3">
                <div className="flex items-center gap-2">
                  <span className="h-2 w-2 rounded-full bg-[var(--accent-orange)]" />
                  <span className="text-xs font-semibold">SSPiano Studio</span>
                </div>
                <button
                  type="button"
                  onClick={() => setMobileOpen(false)}
                  className="rounded p-1 text-[var(--text-muted)]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              {renderNavLinks(false)}
            </aside>
          </div>
        )}

        {/* Main Column */}
        <div className="flex min-w-0 flex-1 flex-col">
          <header className="sticky top-0 z-30 flex h-12 items-center justify-between border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]/95 px-4 backdrop-blur">
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                onClick={() => setMobileOpen(true)}
                className="rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-surface-2)] md:hidden"
                aria-label="Open menu"
              >
                <Menu className="h-4 w-4" />
              </button>
              <div className="flex items-center gap-1.5 text-xs">
                <span className="text-[var(--text-muted)]">SSPiano</span>
                <span className="text-[var(--text-muted)]">/</span>
                <span className="font-medium text-[var(--text-primary)]">
                  {currentNav?.label ?? t.nav.workspace}
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setPaletteOpen(true)}
                className="flex h-7 items-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2.5 text-xs text-[var(--text-secondary)] hover:border-[var(--border-strong)] cursor-pointer"
              >
                <Search className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">{t.nav.searchPlaceholder}</span>
                <kbd className="hidden sm:inline-flex items-center gap-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-1 text-[10px] font-mono text-[var(--text-muted)]">
                  <Command className="h-2.5 w-2.5" />K
                </kbd>
              </button>

              <button
                type="button"
                onClick={() => setLang(lang === "vi" ? "en" : "vi")}
                title="Tiếng Việt / English"
                className="flex h-7 items-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 font-mono text-[11px] font-semibold text-[var(--text-primary)] hover:border-[var(--accent-orange)] cursor-pointer"
              >
                {lang.toUpperCase()}
              </button>

              <button
                type="button"
                onClick={() => setDark((d) => !d)}
                aria-label={t.nav.toggleTheme}
                className="flex h-7 w-7 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
              </button>
            </div>
          </header>

          <main className="flex-1 p-4 md:p-6">{children}</main>
        </div>
      </div>

      {/* Command Palette */}
      {paletteOpen && (
        <div
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 pt-20 px-4"
          onClick={() => setPaletteOpen(false)}
        >
          <div
            className="w-full max-w-lg overflow-hidden rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-2 border-b border-[var(--border-subtle)] px-3 py-2.5">
              <Search className="h-4 w-4 text-[var(--text-muted)]" />
              <input
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={t.nav.searchPlaceholder}
                className="w-full bg-transparent text-xs text-[var(--text-primary)] outline-none placeholder:text-[var(--text-muted)]"
              />
            </div>
            <div className="max-h-80 overflow-y-auto p-2">
              {navItems
                .filter(
                  (n) =>
                    !query.trim() ||
                    n.label.toLowerCase().includes(query.toLowerCase())
                )
                .map((n) => (
                  <button
                    key={n.href}
                    type="button"
                    onClick={() => {
                      setPaletteOpen(false);
                      router.push(n.href);
                    }}
                    className="flex w-full items-center justify-between rounded-md px-2.5 py-2 text-left text-xs hover:bg-[var(--bg-surface-2)] cursor-pointer"
                  >
                    <span>{n.label}</span>
                    <span className="font-mono text-[10px] text-[var(--text-muted)]">
                      {n.href}
                    </span>
                  </button>
                ))}

              {searchResults.length > 0 && (
                <>
                  <div className="mt-2 px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Dataset
                  </div>
                  {searchResults.map((r, idx) => (
                    <button
                      key={`${r.href}-${idx}`}
                      type="button"
                      onClick={() => {
                        setPaletteOpen(false);
                        router.push(r.href);
                      }}
                      className="flex w-full items-center justify-between rounded-md px-2.5 py-2 text-left text-xs hover:bg-[var(--bg-surface-2)] cursor-pointer"
                    >
                      <span className="font-mono">{r.title}</span>
                      <span className="text-[11px] text-[var(--text-muted)]">
                        {r.subtitle}
                      </span>
                    </button>
                  ))}
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </ToastProvider>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  return (
    <LanguageProvider>
      <AppShellInner>{children}</AppShellInner>
    </LanguageProvider>
  );
}
