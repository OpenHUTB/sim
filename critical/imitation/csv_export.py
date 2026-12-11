import csv
import json
import argparse
from pathlib import Path
import numpy as np


def export_npz(path):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    dt = float(meta["fixed_delta_seconds"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("仿真时间步无效")
    with np.load(str(path), allow_pickle=False) as d:
        s = d["states"]
        ns = d["next_states"]
        a = d["actions"]
        c = d["applied_controls"]
        n = len(s)
        if a.ndim != 2 or a.shape[1] not in (1, 2, 3):
            raise ValueError("动作数组应为一、二或三列")
        dim = a.shape[1]
        if (
            s.shape != (n, 10)
            or ns.shape != (n, 10)
            or a.shape != (n, dim)
            or c.shape != (n, 3)
        ):
            raise ValueError("数据数组维度不符合要求")
        action_names = (
            ["policy_u"]
            if dim == 1
            else ["policy_throttle", "policy_brake"]
            + (["policy_steer"] if dim == 3 else [])
        )
        header = (
            [
                "step",
                "time_before_s",
                "time_after_s",
                "frame_before",
                "frame_after",
                "speed_before_kmh",
                "speed_after_kmh",
                "lane_offset_m",
                "heading_sin",
                "heading_cos",
                "target_forward_m",
                "target_lateral_m",
                "relative_forward_speed_ms",
                "relative_lateral_speed_ms",
                "target_valid",
                "remaining_m",
            ]
            + action_names
            + [
                "actual_throttle",
                "actual_brake",
                "actual_steer",
                "terminated",
                "truncated",
                "task_reward",
            ]
        )
        header += ["state_raw_%d" % i for i in range(10)] + [
            "next_state_raw_%d" % i for i in range(10)
        ]
        rows = []
        for i in range(n):
            valid = s[i, 8] > 0.5
            target = (
                [
                    float(s[i, 4] * 50),
                    float(s[i, 5] * 10),
                    float(s[i, 6] * 15),
                    float(s[i, 7] * 5),
                ]
                if valid
                else [""] * 4
            )
            rows.append(
                [
                    i + 1,
                    round(i * dt, 8),
                    round((i + 1) * dt, 8),
                    *d["frames"][i],
                    float(s[i, 0] * 54),
                    float(ns[i, 0] * 54),
                    float(s[i, 1] * 4),
                    s[i, 2],
                    s[i, 3],
                    *target,
                    int(valid),
                    float(s[i, 9] * 80),
                    *a[i],
                    *c[i],
                    bool(d["terminated"][i]),
                    bool(d["truncated"][i]),
                    d["task_rewards"][i],
                    *s[i],
                    *ns[i],
                ]
            )
    dest = path.with_suffix(".csv")
    if dest.exists():
        dest = path.with_name(path.stem + "_export.csv")
        index = 2
        while dest.exists():
            dest = path.with_name(path.stem + "_export_%d.csv" % index)
            index += 1
    with dest.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return dest, n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", nargs="+")
    args = p.parse_args()
    files = set()
    for directory in args.directories:
        files.update(Path(directory).rglob("*.npz"))
    success = []
    failed = []
    for path in sorted(files):
        try:
            dest, n = export_npz(path)
            success.append({"source": str(path), "csv": str(dest), "rows": n})
        except Exception as exc:
            failed.append({"source": str(path), "error": str(exc)})
    print(
        json.dumps(
            {"converted": len(success), "failed": failed, "files": success},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
