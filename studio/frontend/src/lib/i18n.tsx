"use client";

import React, { createContext, useCallback, useContext, useSyncExternalStore } from "react";

export type Lang = "vi" | "en";

const STORAGE_KEY = "sspiano_studio_lang";

function getSnapshot(): Lang {
  if (typeof window === "undefined") return "vi";
  const saved = window.localStorage.getItem(STORAGE_KEY);
  return saved === "en" ? "en" : "vi";
}

function getServerSnapshot(): Lang {
  return "vi";
}

function subscribe(callback: () => void): () => void {
  const onStorage = (e: StorageEvent) => {
    if (e.key === STORAGE_KEY) callback();
  };
  const onCustom = () => callback();
  window.addEventListener("storage", onStorage);
  window.addEventListener("sspiano-lang-change", onCustom);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener("sspiano-lang-change", onCustom);
  };
}

export const TRANSLATIONS = {
  vi: {
    nav: {
      overview: "Tổng quan",
      dataset: "Kho dữ liệu",
      review: "Soát nhãn ảnh",
      detection: "Phòng thử nghiệm",
      experiments: "Kết quả thực nghiệm",
      orb: "Kiểm tra ORB",
      queue: "Hàng đợi duyệt",
      settings: "Cài đặt",
      searchPlaceholder: "Tìm ảnh, hãng đàn, trang...",
      workspace: "Không gian làm việc",
      toggleSidebar: "Thu gọn / mở rộng thanh bên",
      toggleTheme: "Đổi giao diện Sáng / Tối",
    },
    overview: {
      title: "Bàn làm việc nghiên cứu SSPiano",
      subtitle:
        "Kiểm định dữ liệu V4, chẩn đoán ORB cổ điển, và so sánh nhận diện OWLv2 & YOLOv8n.",
      openReview: "Mở Soát nhãn",
      runDetection: "Tải ảnh & Nhận diện",
      sceneDataset: "Ảnh bối cảnh (Dataset)",
      gtBoxes: "Khung Ground Truth",
      openQueue: "Hàng đợi chưa xử lý",
      computeDevice: "Thiết bị tính toán",
      benchmarkTitle: "Bảng tổng hợp nhận diện toàn ảnh",
      fullExperiments: "Xem chi tiết →",
      priorityQueue: "Ưu tiên soát lỗi",
      viewAll: "Xem tất cả →",
      allResolved: "Tất cả mục trong hàng đợi đã được xử lý.",
      recentJobs: "Lịch sử chạy nhận diện gần đây",
      detectionLab: "Phòng thử nghiệm →",
      noJobs: "Chưa có tác vụ nào. Hãy tải ảnh bên ngoài hoặc chọn ảnh mẫu ở Phòng thử nghiệm.",
      negatives: "Âm tính",
      readOnly: "Chỉ đọc",
      totalTracked: "Tổng số mục theo dõi",
    },
    dataset: {
      title: "Khám phá Kho dữ liệu",
      subtitle:
        "Duyệt ảnh bối cảnh V4, 72 mẫu logo chuẩn và ảnh tải lên từ bên ngoài.",
      sceneImages: "Ảnh Dataset",
      templates: "Mẫu Logo (72)",
      uploads: "Ảnh tải lên",
      searchPlaceholder: "Tìm tên file hoặc source_group...",
      allSplits: "Mọi tập (Split)",
      allBrands: "Mọi hãng đàn",
      posAndNeg: "Có nhãn + Âm tính",
      posOnly: "Chỉ ảnh có logo",
      negOnly: "Chỉ ảnh âm tính",
      allReview: "Mọi trạng thái duyệt",
      uploadBtn: "Tải ảnh từ máy",
      noMatches: "Không tìm thấy ảnh phù hợp",
      noMatchesDesc: "Thử xóa bộ lọc hoặc tải lên ảnh mới từ máy tính.",
      inspect: "Xem chi tiết →",
    },
    detection: {
      title: "Phòng thử nghiệm Nhận diện (Detection Lab)",
      subtitle:
        "Tải ảnh piano từ bên ngoài (gán nhãn UNASSIGNED) hoặc chọn ảnh Test để chạy mô hình trên GPU.",
      uploadTitle: "Tải ảnh bên ngoài vào hệ thống",
      uploadHint: "Kéo thả ảnh vào đây hoặc bấm để chọn file (.jpg, .png, .webp)",
      chooseFile: "Chọn ảnh từ máy",
      modelProfile: "Mô hình nhận diện",
      threshold: "Ngưỡng tin cậy (Confidence)",
      inputSource: "Nguồn ảnh đầu vào",
      testSplit: "Tập Test",
      externalUploads: "Ảnh tải lên",
      runBtn: "Chạy nhận diện",
      liveResult: "Kết quả nhận diện",
      cancelBtn: "Hủy tác vụ",
      noImage: "Chưa chọn ảnh",
      noImageDesc: "Tải lên ảnh piano từ máy tính hoặc chọn ảnh từ tập Test để nhận diện.",
      predictedBoxes: "Các khung logo dự đoán",
      submitHint: "Bấm \"Chạy nhận diện\" để xem khung dự đoán và độ tin cậy.",
      zeroDetections: "Không phát hiện logo nào vượt ngưỡng tin cậy.",
      openInReview: "Mở trong Soát nhãn",
      jobHistory: "Lịch sử hàng đợi GPU",
    },
    review: {
      images: "Danh sách ảnh",
      selectPan: "Chọn / Kéo ảnh",
      drawDraft: "Vẽ khung nháp",
      fit: "Vừa khung",
      gtLabel: "Ground Truth (Chỉ đọc)",
      predLabel: "Dự đoán mô hình (Chỉ đọc)",
      draftLabel: "Nháp người duyệt (Sửa được)",
      copyGt: "Chép GT → Nháp",
      noPreds: "Chưa có dự đoán lưu trữ cho ảnh này.",
      decision: "Kết luận duyệt",
      notesPlaceholder: "Ghi chú của người duyệt và bằng chứng...",
      saveBtn: "Lưu bản nháp",
      saving: "Đang lưu...",
    },
    experiments: {
      title: "Kết quả Thực nghiệm (Tasks 03–12)",
      subtitle: "Số liệu thật đọc trực tiếp từ các file CSV kết quả thực nghiệm.",
      fullScene: "So sánh Nhận diện Toàn ảnh (Tập Test)",
      fullSceneSub: "ORB cổ điển, Backprojection+ORB (Tạm thời), OWLv2 zero-shot, và YOLOv8n có giám sát",
      yoloPerBrand: "YOLOv8n theo từng hãng (Task 12)",
      owlv2PerBrand: "OWLv2 tối ưu theo từng hãng (Task 11)",
      resnetTitle: "ResNet18 Phân loại ảnh cắt logo (Task 08)",
      resnetSub: "Chỉ đánh giá trên vùng logo cắt sẵn từ Ground Truth — KHÔNG phải bộ phát hiện toàn ảnh.",
      colorTitle: "Phân tích Histogram màu Bhattacharyya (Task 03)",
      bpTitle: "Đánh giá Backprojection (Task 04 — Tạm thời)",
    },
    orb: {
      title: "Kiểm tra ORB + Ratio Test + RANSAC",
      subtitle:
        "Chẩn đoán điểm đặc trưng ORB, khoảng cách Hamming và lý do loại bỏ Homography (Task 05 / 06).",
      refTemplate: "Mẫu logo chuẩn (Template)",
      selfMatch: "Tự kiểm tra khớp chính nó (Template vs Template)",
      targetScene: "Ảnh bối cảnh đích",
      runBtn: "Chạy kiểm tra ORB",
      emptyHint:
        "Chọn cặp mẫu - ảnh bối cảnh (hoặc bật Tự kiểm tra) rồi bấm Chạy kiểm tra ORB.",
    },
    queue: {
      title: "Hàng đợi Soát nhãn",
      subtitle:
        "Xử lý các ảnh âm tính nghi ngờ, cặp ảnh trùng lặp và dự đoán độ tin cậy thấp.",
      openStudio: "Mở Soát nhãn",
      resolve: "Đã xử lý",
      dismiss: "Bỏ qua",
    },
    settings: {
      title: "Cài đặt & Chẩn đoán hệ thống",
      subtitle:
        "Đổi ngôn ngữ giao diện, xem đường dẫn dữ liệu chỉ đọc và trạng thái GPU.",
      languageTitle: "Ngôn ngữ giao diện (Language)",
      languageDesc: "Chuyển đổi tức thì giữa Tiếng Việt và English cho toàn bộ SSPiano Studio.",
      systemTitle: "Thông tin hệ thống & Đường dẫn",
    },
  },
  en: {
    nav: {
      overview: "Overview",
      dataset: "Dataset Explorer",
      review: "Review Studio",
      detection: "Detection Lab",
      experiments: "Experiments",
      orb: "ORB Inspector",
      queue: "Review Queue",
      settings: "Settings",
      searchPlaceholder: "Search images, brands, routes...",
      workspace: "Workspace",
      toggleSidebar: "Toggle sidebar",
      toggleTheme: "Toggle Light / Dark theme",
    },
    overview: {
      title: "SSPiano Research Workbench",
      subtitle:
        "Dataset V4 verification, classical ORB diagnostics, OWLv2 & YOLOv8n detection comparison.",
      openReview: "Open Review Studio",
      runDetection: "Upload & Detect",
      sceneDataset: "Scene Dataset",
      gtBoxes: "Ground Truth Boxes",
      openQueue: "Open Review Queue",
      computeDevice: "Compute Device",
      benchmarkTitle: "Full-Scene Detection Benchmark",
      fullExperiments: "Full Experiments →",
      priorityQueue: "Priority Review Queue",
      viewAll: "View All →",
      allResolved: "All queued items resolved.",
      recentJobs: "Recent Sandbox Inference Jobs",
      detectionLab: "Detection Lab →",
      noJobs: "No sandbox inference jobs yet. Upload an image or pick a sample in Detection Lab.",
      negatives: "Negatives",
      readOnly: "Read-only",
      totalTracked: "Total tracked items",
    },
    dataset: {
      title: "Dataset Explorer",
      subtitle:
        "Browse verified V4 scene photographs, 72 manufacturer templates, and external uploads.",
      sceneImages: "Scene Images",
      templates: "Logo Templates (72)",
      uploads: "External Uploads",
      searchPlaceholder: "Search filename or source_group...",
      allSplits: "All Splits",
      allBrands: "All Brands",
      posAndNeg: "Pos + Neg",
      posOnly: "Positive Only",
      negOnly: "Negative Only",
      allReview: "All Review States",
      uploadBtn: "Upload Photo",
      noMatches: "No matching images",
      noMatchesDesc: "Try clearing search filters or uploading a new image.",
      inspect: "Inspect →",
    },
    detection: {
      title: "Detection Lab",
      subtitle:
        "Upload external piano photos (UNASSIGNED) or pick Test images to run frozen models on the 6GB GPU queue.",
      uploadTitle: "Upload External Piano Photo",
      uploadHint: "Drag & drop an image here or click to browse (.jpg, .png, .webp)",
      chooseFile: "Choose File",
      modelProfile: "Frozen Model Profile",
      threshold: "Confidence / Threshold",
      inputSource: "Input Image Source",
      testSplit: "Test Split",
      externalUploads: "Uploads",
      runBtn: "Run Inference Job",
      liveResult: "Live Detection Result",
      cancelBtn: "Cancel",
      noImage: "No image selected",
      noImageDesc: "Upload a piano photograph or select a Test image to run detection.",
      predictedBoxes: "Predicted Bounding Boxes",
      submitHint: "Submit an inference job to view predicted boxes and scores.",
      zeroDetections: "0 detections above threshold.",
      openInReview: "Open in Review Studio",
      jobHistory: "Inference Queue History",
    },
    review: {
      images: "Images",
      selectPan: "Select / Pan",
      drawDraft: "Draw Draft",
      fit: "Fit",
      gtLabel: "GT (Read-Only)",
      predLabel: "Predictions (Read-Only)",
      draftLabel: "Reviewer Drafts (Editable)",
      copyGt: "Copy GT → Draft",
      noPreds: "No archived predictions for this image.",
      decision: "Review Decision",
      notesPlaceholder: "Reviewer notes & evidence...",
      saveBtn: "Save Reviewer Draft",
      saving: "Saving...",
    },
    experiments: {
      title: "Experiment Inspector",
      subtitle: "Verified metrics loaded directly from Tasks 03–12 experimental CSV artifacts.",
      fullScene: "Full-Scene Object Detection Benchmark (Test Split)",
      fullSceneSub: "Classical ORB, Backprojection+ORB (PROVISIONAL), Zero-Shot OWLv2, and Supervised YOLOv8n",
      yoloPerBrand: "YOLOv8n Per-Brand Metrics (Task 12)",
      owlv2PerBrand: "OWLv2 Optimized Per-Brand Metrics (Task 11)",
      resnetTitle: "ResNet18 Supplementary Crop Classification (Task 08)",
      resnetSub: "Evaluated on Ground-Truth logo crops only — NOT a full-scene object detector.",
      colorTitle: "Color Histogram Bhattacharyya Analysis (Task 03)",
      bpTitle: "Backprojection Evaluation (Task 04 — PROVISIONAL)",
    },
    orb: {
      title: "ORB + Ratio Test + RANSAC Inspector",
      subtitle:
        "Inspect classical keypoint matching, Hamming distances, and Homography rejection reasons (Task 05 / 06).",
      refTemplate: "Reference Template",
      selfMatch: "Self-Match Sanity Check (Template vs Template)",
      targetScene: "Target Scene Image",
      runBtn: "Run ORB Diagnostics",
      emptyHint:
        "Configure a template-scene pair (or enable Self-Match Sanity Check) and click Run ORB Diagnostics.",
    },
    queue: {
      title: "Review Queue",
      subtitle:
        "Triage flagged negatives, near-duplicate candidates, and low-confidence detections directly in Review Studio.",
      openStudio: "Open in Studio",
      resolve: "Resolve",
      dismiss: "Dismiss",
    },
    settings: {
      title: "Settings & System Diagnostics",
      subtitle:
        "Switch interface language, inspect read-only dataset boundaries, and verify GPU status.",
      languageTitle: "Interface Language",
      languageDesc: "Switch immediately between Vietnamese and English across SSPiano Studio.",
      systemTitle: "System Diagnostics & Paths",
    },
  },
} as const;

interface I18nContextValue {
  lang: Lang;
  setLang: (next: Lang) => void;
  t: (typeof TRANSLATIONS)["vi"] | (typeof TRANSLATIONS)["en"];
}

const I18nContext = createContext<I18nContextValue>({
  lang: "vi",
  setLang: () => {},
  t: TRANSLATIONS.vi,
});

export function LanguageProvider({ children }: { children: React.ReactNode }) {
  const lang = useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);

  const setLang = useCallback((next: Lang) => {
    if (typeof window !== "undefined") {
      window.localStorage.setItem(STORAGE_KEY, next);
      window.dispatchEvent(new Event("sspiano-lang-change"));
    }
  }, []);

  return (
    <I18nContext.Provider value={{ lang, setLang, t: TRANSLATIONS[lang] }}>
      {children}
    </I18nContext.Provider>
  );
}

export function useI18n() {
  return useContext(I18nContext);
}
