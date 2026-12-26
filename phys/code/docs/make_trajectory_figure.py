# -*- coding: utf-8 -*-
"""从 run_stage1_20s.csv 生成阶段一车辆俯视轨迹图（无 matplotlib 依赖，仅需 Pillow）。

用法：
    python make_trajectory_figure.py            # 同目录 run_stage1_20s.csv -> trajectory_stage1.png
"""
import csv
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "run_stage1_20s.csv")
OUT_PATH = os.path.join(HERE, "trajectory_stage1.png")

FIELD_HALF = 40.0     # 场地半边长 (m)
WALL_T = 0.5          # 墙厚 (m)

W, H = 1400, 1250
MARGIN_L, MARGIN_R, MARGIN_T, MARGIN_B = 110, 40, 90, 90

PHASE_STYLE = {
    "settle": ((120, 120, 120), "静置 settle"),
    "accel":  ((40, 160, 70),   "加速 accel"),
    "turn":   ((30, 110, 210),  "转弯 turn"),
    "brake":  ((235, 150, 20),  "制动 brake"),
    "impact": ((210, 40, 40),   "碰撞 impact"),
}


def load_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        lines = [ln for ln in f if not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    for r in reader:
        rows.append({k: float(v) if k != "phase" else v for k, v in r.items()})
    return rows


def pick_font(size, bold=False):
    candidates = ["msyhbd.ttc", "msyh.ttc", "simhei.ttf", "simsun.ttc"] if bold else \
                 ["msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc"]
    for name in candidates:
        p = os.path.join("C:\\Windows\\Fonts", name)
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def main():
    rows = load_rows(CSV_PATH)
    if not rows:
        raise SystemExit("CSV 为空: %s" % CSV_PATH)

    f_title = pick_font(34, bold=True)
    f_sub = pick_font(20)
    f_axis = pick_font(19)
    f_leg = pick_font(19)
    f_note = pick_font(18)

    # 世界坐标 -> 像素：保持等比例，视野覆盖 ±(FIELD_HALF + WALL_T) 再留 3 m
    lim = FIELD_HALF + WALL_T + 3.0
    plot_w = W - MARGIN_L - MARGIN_R
    plot_h = H - MARGIN_T - MARGIN_B
    scale = min(plot_w, plot_h) / (2 * lim)
    cx = MARGIN_L + plot_w / 2
    cy = MARGIN_T + plot_h / 2

    def to_px(x, z):  # 世界 X 向右，Z 向上
        return cx + x * scale, cy - z * scale

    img = Image.new("RGB", (W, H), (250, 250, 252))
    d = ImageDraw.Draw(img)

    # 场地底面
    d.rectangle([to_px(-FIELD_HALF, FIELD_HALF), to_px(FIELD_HALF, -FIELD_HALF)],
                fill=(238, 242, 238), outline=(200, 205, 200))

    # 网格（每 10 m）
    v = -FIELD_HALF
    while v <= FIELD_HALF + 1e-6:
        if abs(v) > 1e-6:
            d.line([to_px(v, -FIELD_HALF), to_px(v, FIELD_HALF)], fill=(222, 226, 222))
            d.line([to_px(-FIELD_HALF, v), to_px(FIELD_HALF, v)], fill=(222, 226, 222))
        v += 10.0

    # 四面围墙（±(FIELD_HALF + WALL_T/2) 处的薄条）
    wall_c = FIELD_HALF + WALL_T / 2
    wall_col = (90, 90, 100)
    for x0, x1, z0, z1 in [
        (-wall_c - WALL_T / 2, wall_c + WALL_T / 2, wall_c - WALL_T / 2, wall_c + WALL_T / 2),
        (-wall_c - WALL_T / 2, wall_c + WALL_T / 2, -wall_c - WALL_T / 2, -wall_c + WALL_T / 2),
        (-wall_c - WALL_T / 2, -wall_c + WALL_T / 2, -wall_c, wall_c),
        (wall_c - WALL_T / 2, wall_c + WALL_T / 2, -wall_c, wall_c),
    ]:
        d.rectangle([to_px(x0, z1), to_px(x1, z0)], fill=wall_col)

    # 轨迹：按阶段分段着色
    segs = []
    cur_phase, cur_pts = None, []
    for r in rows:
        ph = r["phase"]
        if ph != cur_phase:
            if cur_pts:
                segs.append((cur_phase, cur_pts))
            if cur_pts:
                cur_pts = [cur_pts[-1]]      # 保证段间连续
            cur_phase = ph
        cur_pts.append((r["px"], r["pz"]))
    if cur_pts:
        segs.append((cur_phase, cur_pts))

    for ph, pts in segs:
        color = PHASE_STYLE.get(ph, ((0, 0, 0), ph))[0]
        px = [to_px(x, z) for x, z in pts]
        if len(px) >= 2:
            d.line(px, fill=color, width=4, joint="curve")

    # 起点 / 终点
    sx, sz = rows[0]["px"], rows[0]["pz"]
    ex, ez = rows[-1]["px"], rows[-1]["pz"]
    p = to_px(sx, sz)
    d.ellipse([p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9], fill=(255, 255, 255), outline=(30, 30, 30), width=3)
    d.text((p[0] + 14, p[1] - 30), "起点", font=f_note, fill=(30, 30, 30))

    p = to_px(ex, ez)
    d.ellipse([p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10], fill=(210, 40, 40), outline=(120, 0, 0), width=2)
    d.text((p[0] + 14, p[1] + 8), "终止/碰撞点", font=f_note, fill=(150, 20, 20))

    # 刻度
    for v in range(-40, 41, 20):
        x, y = to_px(v, -lim + 0.6)
        d.text((x - 12, MARGIN_T + plot_h + 8), "%d" % v, font=f_axis, fill=(70, 70, 70))
        x2, y2 = to_px(-lim + 0.6, v)
        d.text((MARGIN_L - 42, y2 - 10), "%d" % v, font=f_axis, fill=(70, 70, 70))

    # 标题与说明
    d.text((MARGIN_L, 26), "阶段一：车辆俯视轨迹（20 s / 1200 帧 / dt=1/60 s）",
           font=f_title, fill=(25, 25, 35))

    peak = max(rows, key=lambda r: r["speed"])
    max_yaw = max(rows, key=lambda r: abs(r["yaw_deg"]))
    impact_t = next((r["t"] for r in rows if r["impact"] > 0.5), None)
    info = "峰值速度 %.2f m/s @ t=%.2f s   |   最大横摆 %.1f°   |   首次接触围墙 t=%s s" % (
        peak["speed"], peak["t"], max_yaw["yaw_deg"],
        ("%.2f" % impact_t) if impact_t is not None else "——")
    d.text((MARGIN_L, 66), info, font=f_sub, fill=(90, 90, 100))

    # 图例
    lx, ly = MARGIN_L + 10, MARGIN_T + 12
    for ph, (color, label) in PHASE_STYLE.items():
        if not any(s[0] == ph for s in segs):
            continue
        d.line([(lx, ly + 10), (lx + 34, ly + 10)], fill=color, width=5)
        d.text((lx + 42, ly), label, font=f_leg, fill=(40, 40, 40))
        ly += 30
    d.text((lx, ly + 4), "灰色薄条 = 围墙（±40 m + 0.5 m 厚）", font=f_note, fill=(90, 90, 100))

    img.save(OUT_PATH)
    print("saved:", OUT_PATH)
    print("rows=%d  peak=%.2f m/s  max_yaw=%.1f deg  impact_t=%s" %
          (len(rows), peak["speed"], max_yaw["yaw_deg"], impact_t))


if __name__ == "__main__":
    main()
