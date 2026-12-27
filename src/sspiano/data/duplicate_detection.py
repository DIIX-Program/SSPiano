"""Multi-stage exact and near-duplicate detection for SSPiano (Task 02.3.2).

Stages:
A. Exact file duplicates via SHA-256.
B. Perceptual similarity via dHash and pHash (Hamming distance).
C. Structural similarity (SSIM) on consistently resized grayscale pairs.
D. Local feature matching (ORB + Hamming + Lowe's Ratio Test + RANSAC Homography).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class DuplicateConfig:
    """Configurable thresholds for multi-stage duplicate candidate generation."""

    dhash_threshold: int = 10
    phash_threshold: int = 10
    ssim_size: int = 256
    ssim_candidate_threshold: float = 0.70
    orb_nfeatures: int = 1000
    orb_ratio_threshold: float = 0.75
    ransac_reproj_threshold: float = 5.0
    min_orb_inliers: int = 12


@dataclass(frozen=True)
class ImageSignature:
    """Precomputed hash signatures for one image."""

    filename: str
    split: str
    path: Path
    sha256: str
    dhash: int
    phash: int


def read_image_bgr_unicode(image_path: Path) -> np.ndarray:
    """Read an image in BGR format safely on Windows Unicode paths."""
    raw = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Unable to decode image: {image_path}")
    return img


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(gray: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) from a grayscale image."""
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bit)
    return val


def compute_phash(gray: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """Compute 64-bit DCT perceptual hash (pHash) from a grayscale image."""
    img_size = hash_size * highfreq_factor
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    dct_low = dct[:hash_size, :hash_size]
    # Exclude DC component [0, 0] when computing median
    flat = dct_low.flatten()
    med = float(np.median(flat[1:]))
    bits = flat > med
    val = 0
    for bit in bits:
        val = (val << 1) | int(bit)
    return val


def hamming_distance_int(a: int, b: int) -> int:
    """Compute Hamming distance between two integer bitmasks."""
    return (a ^ b).bit_count()


def compute_ssim_gray(img_a: np.ndarray, img_b: np.ndarray, size: int = 256) -> float:
    """Compute Wang et al. (2004) SSIM on two grayscale images resized to (size, size)."""
    a = cv2.resize(img_a, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64)
    b = cv2.resize(img_b, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / denominator
    return float(np.mean(ssim_map))


def compute_orb_geometric_match(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    nfeatures: int = 1000,
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 5.0,
) -> Tuple[int, int, int, int]:
    """Run ORB + Hamming KNN + Ratio Test + RANSAC Homography between two grayscale images.

    Returns ``(kp_a_count, kp_b_count, good_matches_count, ransac_inliers_count)``.
    """
    orb = cv2.ORB_create(nfeatures=nfeatures)
    kp_a, desc_a = orb.detectAndCompute(gray_a, None)
    kp_b, desc_b = orb.detectAndCompute(gray_b, None)

    n_kp_a = len(kp_a) if kp_a is not None else 0
    n_kp_b = len(kp_b) if kp_b is not None else 0
    if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
        return n_kp_a, n_kp_b, 0, 0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = matcher.knnMatch(desc_a, desc_b, k=2)

    good_matches = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < ratio_thresh * n.distance:
            good_matches.append(m)

    if len(good_matches) < 4:
        return n_kp_a, n_kp_b, len(good_matches), 0

    src_pts = np.float32([kp_a[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_b[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
    inliers = int(mask.sum()) if mask is not None else 0
    return n_kp_a, n_kp_b, len(good_matches), inliers


def compute_all_signatures(
    image_records: List[Tuple[str, str, Path]],
) -> Tuple[List[ImageSignature], Dict[str, np.ndarray]]:
    """Compute SHA-256, dHash, and pHash for all images and cache grayscale arrays."""
    signatures: List[ImageSignature] = []
    gray_cache: Dict[str, np.ndarray] = {}
    for fname, split, path in image_records:
        bgr = read_image_bgr_unicode(path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_cache[fname] = gray
        signatures.append(
            ImageSignature(
                filename=fname,
                split=split,
                path=path,
                sha256=compute_sha256(path),
                dhash=compute_dhash(gray),
                phash=compute_phash(gray),
            )
        )
    return signatures, gray_cache


def find_exact_duplicates(signatures: List[ImageSignature]) -> List[Dict[str, object]]:
    """Group images sharing an identical SHA-256 hash."""
    by_hash: Dict[str, List[ImageSignature]] = {}
    for sig in signatures:
        by_hash.setdefault(sig.sha256, []).append(sig)

    rows: List[Dict[str, object]] = []
    group_idx = 0
    for sha, group in sorted(by_hash.items()):
        if len(group) < 2:
            continue
        group_idx += 1
        splits = sorted({g.split for g in group})
        cross_split = len(splits) > 1
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                rows.append(
                    {
                        "exact_group_id": f"EXACT_{group_idx:03d}",
                        "sha256": sha,
                        "image_a": group[i].filename,
                        "split_a": group[i].split,
                        "image_b": group[j].filename,
                        "split_b": group[j].split,
                        "cross_split": cross_split,
                    }
                )
    return rows


def find_near_duplicate_candidates(
    signatures: List[ImageSignature],
    gray_cache: Dict[str, np.ndarray],
    cfg: Optional[DuplicateConfig] = None,
) -> List[Dict[str, object]]:
    """Evaluate perceptual hashes, SSIM, and ORB+RANSAC for candidate pairs."""
    if cfg is None:
        cfg = DuplicateConfig()

    candidates: List[Dict[str, object]] = []
    n = len(signatures)
    for i in range(n):
        sig_a = signatures[i]
        for j in range(i + 1, n):
            sig_b = signatures[j]
            d_dist = hamming_distance_int(sig_a.dhash, sig_b.dhash)
            p_dist = hamming_distance_int(sig_a.phash, sig_b.phash)
            is_exact = sig_a.sha256 == sig_b.sha256

            if not is_exact and d_dist > cfg.dhash_threshold and p_dist > cfg.phash_threshold:
                continue

            gray_a = gray_cache[sig_a.filename]
            gray_b = gray_cache[sig_b.filename]
            ssim_score = compute_ssim_gray(gray_a, gray_b, size=cfg.ssim_size)
            _, _, good_matches, orb_inliers = compute_orb_geometric_match(
                gray_a,
                gray_b,
                nfeatures=cfg.orb_nfeatures,
                ratio_thresh=cfg.orb_ratio_threshold,
                ransac_thresh=cfg.ransac_reproj_threshold,
            )

            candidates.append(
                {
                    "image_a": sig_a.filename,
                    "split_a": sig_a.split,
                    "image_b": sig_b.filename,
                    "split_b": sig_b.split,
                    "cross_split": sig_a.split != sig_b.split,
                    "exact_sha256_match": is_exact,
                    "dhash_distance": d_dist,
                    "phash_distance": p_dist,
                    "ssim": round(ssim_score, 4),
                    "orb_good_matches": good_matches,
                    "orb_ransac_inliers": orb_inliers,
                    "strong_visual_match": bool(
                        is_exact
                        or ssim_score >= cfg.ssim_candidate_threshold
                        or orb_inliers >= cfg.min_orb_inliers
                    ),
                }
            )
    return candidates
