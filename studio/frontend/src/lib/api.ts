export const API_BASE =
  process.env.NEXT_PUBLIC_STUDIO_API_URL || "http://localhost:8000";

export interface DatasetItem {
  filename: string;
  split: string;
  source_type: string;
  source_group: string;
  is_negative: boolean;
  box_count: number;
  class_ids: number[];
  brands: string[];
  width: number;
  height: number;
  review_status: string;
}

export interface TemplateItem {
  filename: string;
  brand: string;
  class_id: number;
  variant: string;
  source_type: string;
}

export interface YoloBox {
  class_id: number;
  brand: string;
  x_center: number;
  y_center: number;
  width: number;
  height: number;
  score?: number;
  source?: string;
  model?: string;
  bbox_xyxy?: number[];
  decision?: "APPROVED" | "REJECTED" | "PENDING";
}

export interface ReviewDraft {
  filename: string;
  split: string;
  status: "PENDING" | "APPROVED" | "REJECTED" | "FLAGGED";
  notes: string;
  boxes: YoloBox[];
  updated_at?: string;
}

export interface ReviewDetail {
  filename: string;
  split: string;
  width: number;
  height: number;
  gt_read_only: boolean;
  gt_boxes: YoloBox[];
  predictions: YoloBox[];
  review_draft: ReviewDraft | null;
}

export interface QueueItem {
  filename: string;
  split: string;
  priority: string;
  reason: string;
  status: "OPEN" | "RESOLVED" | "DISMISSED";
  updated_at?: string;
}

export interface ProfileInfo {
  id: string;
  name: string;
  type: string;
  checkpoint_ready: boolean;
  config: Record<string, unknown>;
}

export interface InferenceJob {
  job_id: string;
  profile_id: string;
  image_source: string;
  filename: string;
  split: string;
  status: string;
  runtime_ms?: number | null;
  error?: string | null;
  predictions?: YoloBox[];
  created_at?: string;
  updated_at?: string;
}

export interface OrbInspectResult {
  template_filename: string;
  scene_filename: string;
  self_match_sanity: boolean;
  ref_keypoints: number;
  scene_keypoints: number;
  knn_matches: number;
  good_matches: number;
  mean_d1: number | null;
  mean_d2: number | null;
  mean_ratio: number | null;
  ransac_inliers: number;
  inlier_ratio: number;
  reprojection_error: number | null;
  accepted: boolean;
  rejection_reason: string;
  bbox_xyxy: number[] | null;
  runtime_ms: number;
  visualization_data_url: string;
}

export function imageUrl(split: string, filename: string, thumb?: number): string {
  const base = `${API_BASE}/api/images/${encodeURIComponent(split)}/${encodeURIComponent(filename)}`;
  return thumb ? `${base}?thumb=${thumb}` : base;
}

export function templateImageUrl(filename: string, thumb?: number): string {
  const base = `${API_BASE}/api/template-images/${encodeURIComponent(filename)}`;
  return thumb ? `${base}?thumb=${thumb}` : base;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    cache: "no-store",
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const studioApi = {
  health: () => request<{ status: string; service: string; cuda: boolean }>("/api/health"),
  overview: () =>
    request<{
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
    }>("/api/overview"),
  dataset: (params: Record<string, string | number | boolean | undefined>) => {
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== "ALL") sp.set(k, String(v));
    });
    return request<{ total: number; page: number; page_size: number; items: DatasetItem[] }>(
      `/api/dataset?${sp.toString()}`
    );
  },
  templates: (brand?: string) =>
    request<{ total: number; items: TemplateItem[] }>(
      `/api/templates${brand && brand !== "ALL" ? `?brand=${encodeURIComponent(brand)}` : ""}`
    ),
  reviewDetail: (split: string, filename: string) =>
    request<ReviewDetail>(
      `/api/review/${encodeURIComponent(split)}/${encodeURIComponent(filename)}`
    ),
  saveReview: (
    filename: string,
    payload: {
      split: string;
      status: string;
      notes: string;
      boxes: YoloBox[];
    }
  ) =>
    request<ReviewDraft>(`/api/review/${encodeURIComponent(filename)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  queue: () => request<{ total: number; items: QueueItem[] }>("/api/queue"),
  updateQueueStatus: (filename: string, status: string) =>
    request<{ filename: string; status: string }>(`/api/queue/${encodeURIComponent(filename)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status }),
    }),
  uploads: () => request<{ items: DatasetItem[] }>("/api/uploads"),
  uploadImage: async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<DatasetItem>("/api/uploads", {
      method: "POST",
      body: fd,
    });
  },
  profiles: () => request<{ profiles: ProfileInfo[] }>("/api/profiles"),
  jobs: () => request<{ items: InferenceJob[] }>("/api/jobs"),
  jobDetail: (jobId: string) => request<InferenceJob>(`/api/jobs/${encodeURIComponent(jobId)}`),
  submitJob: (payload: {
    profile_id: string;
    image_source: string;
    filename: string;
    split: string;
    conf_threshold?: number;
  }) =>
    request<InferenceJob>("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  cancelJob: (jobId: string) =>
    request<{ job_id: string; status: string }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),
  experiments: () =>
    request<{
      full_scene_detection: Record<string, unknown>[];
      yolo_per_brand: Record<string, unknown>[];
      owlv2_task11_per_brand: Record<string, unknown>[];
      resnet18_classification: Record<string, unknown>[];
      color_analysis_task03: Record<string, unknown>[];
      backprojection_task04: Record<string, unknown>[];
      sandbox_jobs: InferenceJob[];
    }>("/api/experiments"),
  inspectOrb: (payload: {
    template_filename: string;
    scene_split: string;
    scene_filename: string;
    nfeatures: number;
    ratio_threshold: number;
    min_matches: number;
    min_inliers: number;
    self_match_sanity: boolean;
  }) =>
    request<OrbInspectResult>("/api/orb/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  exportApproved: () =>
    request<{
      export_dir: string;
      exported_images: number;
      approved_boxes: number;
      rejected_boxes: number;
    }>("/api/export/approved", { method: "POST" }),
  settings: () => request<Record<string, unknown>>("/api/settings"),
  search: (q: string) =>
    request<{
      images: { filename: string; split: string; brands: string[] }[];
      brands: string[];
      profiles: { id: string; name: string }[];
    }>(`/api/search?q=${encodeURIComponent(q)}`),
};
