"""Environment validation script for the SSPiano Computer Vision project.

Verifies:
A. Python 3.12.x inside the project's `.venv` virtual environment.
B. Required package imports from `.venv` and OpenCV classical CV APIs + ORB smoke test.
C. Actual CUDA tensor allocation and matrix multiplication computation.
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
from pathlib import Path
from typing import Tuple


REQUIRED_PACKAGES: Tuple[Tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("cv2", "opencv-python"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("sklearn", "scikit-learn"),
    ("PIL", "Pillow"),
    ("yaml", "PyYAML"),
    ("tqdm", "tqdm"),
    ("pytest", "pytest"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
)


def check_python_environment() -> bool:
    """Verify Python 3.12.x and confirm execution inside SSPiano/.venv."""
    print("--- A. Python & Virtual Environment Validation ---")
    major, minor, micro = sys.version_info[:3]
    exe_path = Path(sys.executable).resolve()
    prefix_path = Path(sys.prefix).resolve()
    base_prefix_path = Path(sys.base_prefix).resolve()
    in_venv = prefix_path != base_prefix_path

    print(f"Python Version : {major}.{minor}.{micro}")
    print(f"Platform       : {platform.platform()}")
    print(f"sys.executable : {exe_path}")
    print(f"sys.prefix     : {prefix_path}")
    print(f"In virtualenv  : {in_venv}")

    if (major, minor) != (3, 12):
        print("[FAIL] Expected Python 3.12.x")
        return False
    if not in_venv or ".venv" not in prefix_path.parts:
        print("[FAIL] Not running inside SSPiano/.venv")
        return False
    print("[PASS] Python 3.12.x and .venv verified.")
    return True


def check_packages() -> bool:
    """Import all required packages and verify they load from .venv."""
    print("\n--- Package Import & Location Validation ---")
    prefix_norm = os.path.normcase(str(Path(sys.prefix).resolve()))
    all_ok = True

    for import_name, dist_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "unknown")
            mod_file = getattr(module, "__file__", "") or ""
            in_prefix = os.path.normcase(str(Path(mod_file).resolve())).startswith(prefix_norm) if mod_file else False
            status = "PASS" if in_prefix else "WARN"
            if not in_prefix:
                all_ok = False
            print(f"[{status}] {dist_name:<15} {version:<14} (from .venv: {in_prefix})")
        except ImportError as exc:
            print(f"[FAIL] {dist_name:<15} import error: {exc}")
            all_ok = False

    return all_ok


def check_opencv_apis() -> bool:
    """Verify required OpenCV APIs exist/are callable and run a synthetic ORB test."""
    print("\n--- B. OpenCV API & Synthetic ORB Smoke Test ---")
    import cv2
    import numpy as np

    required_apis = (
        "ORB_create",
        "BFMatcher",
        "findHomography",
        "calcBackProject",
        "compareHist",
    )
    all_ok = True
    for api_name in required_apis:
        attr = getattr(cv2, api_name, None)
        callable_ok = callable(attr)
        print(f"[{'PASS' if callable_ok else 'FAIL'}] cv2.{api_name} callable: {callable_ok}")
        if not callable_ok:
            all_ok = False

    try:
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(img, (40, 40), (140, 140), (255, 255, 255), 3)
        cv2.circle(img, (220, 120), 45, (200, 200, 200), 3)
        cv2.line(img, (20, 200), (300, 200), (180, 180, 180), 2)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(nfeatures=500)
        keypoints, descriptors = orb.detectAndCompute(gray, None)
        kp_count = len(keypoints) if keypoints is not None else 0
        desc_shape = descriptors.shape if descriptors is not None else None
        if kp_count == 0 or descriptors is None:
            print(f"[FAIL] Synthetic ORB extracted 0 keypoints (descriptors={desc_shape})")
            return False
        print(f"[PASS] Synthetic ORB test: keypoints={kp_count}, descriptors.shape={desc_shape}")
    except Exception as exc:
        print(f"[FAIL] Synthetic ORB test raised exception: {exc}")
        return False

    return all_ok


def check_cuda_computation() -> bool:
    """Verify actual CUDA tensor allocation, matmul, synchronization, and VRAM."""
    print("\n--- C. CUDA Computation Smoke Test ---")
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        print(f"PyTorch CUDA available : {cuda_available}")
        print(f"PyTorch CUDA build     : {torch.version.cuda}")
        if not cuda_available:
            print("[FAIL] CUDA is not available.")
            return False

        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        print(f"GPU Name               : {props.name}")
        print(
            f"VRAM (Free / Total)    : "
            f"{free_bytes / (1024 ** 3):.2f} GiB / {total_bytes / (1024 ** 3):.2f} GiB"
        )

        a = torch.randn((512, 512), device=device, dtype=torch.float32)
        b = torch.randn((512, 512), device=device, dtype=torch.float32)
        c = a @ b
        torch.cuda.synchronize()

        is_cuda = c.device.type == "cuda"
        is_finite = bool(torch.isfinite(c).all().item())
        print(f"Output tensor device   : {c.device} (is_cuda={is_cuda})")
        print(f"Output tensor finite   : {is_finite}")
        if not (is_cuda and is_finite):
            print("[FAIL] CUDA computation output validation failed.")
            return False

        print("[PASS] CUDA matrix multiplication smoke test passed.")
        return True
    except Exception as exc:
        print(f"[FAIL] CUDA computation test raised exception: {exc!r}")
        return False


def main() -> int:
    """Run all environment checks and return 0 on success, 1 on failure."""
    py_ok = check_python_environment()
    pkg_ok = check_packages()
    cv_ok = check_opencv_apis()
    cuda_ok = check_cuda_computation()

    if not (py_ok and pkg_ok and cv_ok and cuda_ok):
        print("\nEnvironment verification FAILED.")
        return 1
    print("\nEnvironment verification PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
