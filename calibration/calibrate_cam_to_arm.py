# calibration/calibrate_cam_to_arm.py
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # ~/xarm_apple_pickup
DATA_DIR = ROOT / "data" / "calibration"

CAM_NPY = DATA_DIR / "cam_points.npy"
ARM_NPY = DATA_DIR / "arm_points.npy"
OUT_T   = DATA_DIR / "T_base_cam.npy"


def rigid_transform_3d(A: np.ndarray, B: np.ndarray):
    """
    Find R, t such that:  B ≈ R*A + t
    A, B: (N,3)
    Returns:
      R: (3,3)
      t: (3,)
    """
    if A.shape != B.shape:
        raise ValueError(f"A and B must have same shape. Got {A.shape} vs {B.shape}")

    N = A.shape[0]
    if N < 3:
        raise ValueError("Need at least 3 points; use 10–15 for good calibration.")

    centroid_A = A.mean(axis=0)
    centroid_B = B.mean(axis=0)

    AA = A - centroid_A
    BB = B - centroid_B

    H = AA.T @ BB
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Reflection fix
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = centroid_B - (R @ centroid_A)
    return R, t


def main():
    # Path-safe existence check
    if not CAM_NPY.exists() or not ARM_NPY.exists():
        raise FileNotFoundError(
            "Missing cam_points.npy or arm_points.npy.\n"
            f"Expected:\n  {CAM_NPY}\n  {ARM_NPY}\n"
            "Run collect_points first."
        )

    A = np.load(CAM_NPY).astype(np.float64)  # camera points (N,3)
    B = np.load(ARM_NPY).astype(np.float64)  # arm base TCP points (N,3)

    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != 3 or B.shape[1] != 3:
        raise ValueError("Point files must be shape (N,3).")

    if len(A) != len(B):
        raise ValueError("cam_points and arm_points lengths differ.")

    N = len(A)
    print(f"Loaded {N} point pairs.")

    R, t = rigid_transform_3d(A, B)

    # Compute errors in arm-base space
    B_pred = (A @ R.T) + t  # (N,3)
    errs = np.linalg.norm(B_pred - B, axis=1)
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    mean_err = float(np.mean(errs))
    max_err = float(np.max(errs))

    print("\n=== Calibration Fit Error (meters) ===")
    print(f"RMSE:     {rmse:.4f} m")
    print(f"Mean:     {mean_err:.4f} m")
    print(f"Max:      {max_err:.4f} m")

    # Build 4x4 transform
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_T, T)

    print("\nSaved transform:")
    print(f"  {OUT_T}")
    print("\nT_base_cam =")
    np.set_printoptions(precision=6, suppress=True)
    print(T)


if __name__ == "__main__":
    main()
