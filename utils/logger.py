import os, json, csv, time
from dataclasses import dataclass
from datetime import datetime

@dataclass
class RunPaths:
    run_dir: str
    frames_dir: str
    meta_path: str
    vision_csv: str
    calib_csv: str
    robot_csv: str

def new_run(root="logs/runs", tag="apple_pick"):
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(root, f"{ts}_{tag}")
    frames_dir = os.path.join(run_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    return RunPaths(
        run_dir=run_dir,
        frames_dir=frames_dir,
        meta_path=os.path.join(run_dir, "meta.json"),
        vision_csv=os.path.join(run_dir, "vision.csv"),
        calib_csv=os.path.join(run_dir, "calibration.csv"),
        robot_csv=os.path.join(run_dir, "robot.csv"),
    )

def write_meta(meta_path, meta: dict):
    meta["created_at"] = datetime.now().isoformat()
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)


def _append_csv(path, fieldnames, rowdict):
    """
    Append a dict row to a CSV. If the CSV exists and has headers, it will use them.
    If rowdict contains new keys, it will expand headers safely.
    """
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # If file doesn't exist, create with current keys union fieldnames
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        # Expand fieldnames with any rowdict keys
        fn = list(dict.fromkeys(list(fieldnames) + list(rowdict.keys())))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn)
            w.writeheader()
            w.writerow(rowdict)
        return

    # File exists: read existing header
    with open(path, "r", newline="") as f:
        r = csv.reader(f)
        existing_header = next(r, None)

    if not existing_header:
        # corrupted/empty -> rewrite
        fn = list(dict.fromkeys(list(fieldnames) + list(rowdict.keys())))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn)
            w.writeheader()
            w.writerow(rowdict)
        return

    # If row has new keys, rewrite file with expanded header
    new_keys = [k for k in rowdict.keys() if k not in existing_header]
    if new_keys:
        expanded = existing_header + new_keys
        # read all existing rows as dicts
        with open(path, "r", newline="") as f:
            dr = csv.DictReader(f)
            rows = list(dr)

        # rewrite with expanded header
        with open(path, "w", newline="") as f:
            dw = csv.DictWriter(f, fieldnames=expanded)
            dw.writeheader()
            for row in rows:
                dw.writerow(row)
            dw.writerow(rowdict)
        return

    # Normal append
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=existing_header)
        w.writerow(rowdict)


def log_vision(path, row: dict):
    fields = [
        "t", "frame_id",
        "detected", "u", "v", "depth_m",
        "Xc", "Yc", "Zc",            # camera frame
        "note"
    ]
    _append_csv(path, fields, row)

def log_calib(path, row: dict):
    fields = ["t", "pair_id", "Xc", "Yc", "Zc", "Xb", "Yb", "Zb", "note"]
    _append_csv(path, fields, row)

def log_robot(path, row: dict):
    fields = ["t", "event", "xb", "yb", "zb", "xmm", "ymm", "zmm", "result", "note"]
    _append_csv(path, fields, row)

def now():
    return time.time()
