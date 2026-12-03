"""
Evaluation for Chapter 8 of the thesis.

1. run_evaluation() runs every prompt condition on a set of KITTI frames and saves each raw
   answer, with its format-check result, to a JSON-lines file. Nothing is scored by hand here.
2. soc_table() counts Structured Output Compliance (SOC) from that file.
3. write_judging_sheet() writes a CSV sheet and an HTML page with, for every frame, the
   images, the KITTI ground-truth objects sorted by distance, and each answer's top hazard
   and hazard ranking. A person fills in the sheet following JUDGING_RULES.
4. score_judging_sheet() turns the filled sheet into counts: Hazard Identification Accuracy
   (HIA) per condition, proximity-correct ranking per condition, and the Depth-Awareness
   Gain (DAG) with its control.
"""
import base64
import csv
import html
import io
import json
import os
import re
from collections import OrderedDict

from src.scene_analyzer import check_format

FRAMES_DEFAULT = [f"{i:06d}" for i in range(20)]  # KITTI training frames 000000 to 000019

# (condition name, prompt mode, input image)
CONDITIONS = [
    ("full_analysis_rgb", "full_analysis", "rgb"),
    ("hazard_only_rgb", "hazard_only", "rgb"),
    ("object_count_rgb", "object_count", "rgb"),
    ("depth_aware_overlay", "depth_aware", "overlay"),
    ("depth_aware_rgb", "depth_aware", "rgb"),  # control: depth prompt on the plain image
]
JUDGED = ["full_analysis_rgb", "hazard_only_rgb", "depth_aware_overlay", "depth_aware_rgb"]
RANKED = ["full_analysis_rgb", "depth_aware_overlay", "depth_aware_rgb"]

ROAD_USERS = ("Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram")

JUDGING_RULES = """\
How to fill in the judging sheet (one row per frame and condition)

hia (Y/N): is the hazard the model ranks first the right one?
  Y if it is a real object in the image that a careful driver would treat as the main hazard:
    - a pedestrian or cyclist within 25 m, or
    - a vehicle in, or moving into, the ego lane within 25 m, or
    - if neither is present, the nearest road user ahead.
  Y also if no road user is within 50 m and the model reports no hazard or only a LOW one.
  N if the top hazard is not in the image (hallucinated), cannot be seen by a forward camera
  (for example "behind"), or a more relevant object of the kinds above is ranked lower.

proximity_order (Y/N, only rows marked "fill"): are the hazards ranked by true distance?
  Y if every hazard the model lists is a real object, they appear nearest first (differences
  under 2 m do not count), and the nearest road user within 50 m in the camera view is listed.
  Y also if no road user is within 50 m and the model lists no hazard.
  N if a listed hazard is not in the image, two real objects are out of order by more than
  2 m, or the nearest road user is missing.

Use the ground-truth list (KITTI labels, distance from the camera, side) and the images.
Write anything unclear in "notes".
"""


# ─── Ground truth ────────────────────────────────────────


def load_kitti_labels(label_path):
    """KITTI label_2 file as a list of objects with class, distance (m) and side, nearest first."""
    objs = []
    with open(label_path) as f:
        for line in f:
            p = line.split()
            if not p or p[0] in ("DontCare", "Misc"):
                continue
            x, z = float(p[11]), float(p[13])
            side = "left" if x < -1.8 else ("right" if x > 1.8 else "ahead")
            objs.append({"cls": p[0], "truncated": float(p[1]), "occluded": int(float(p[2])),
                         "x": round(x, 1), "z": round(z, 1),
                         "dist": round((x ** 2 + z ** 2) ** 0.5, 1), "side": side})
    return sorted(objs, key=lambda o: o["dist"])


def format_ground_truth(objs, max_dist=60.0):
    """One line per object, nearest first, for the judging sheet."""
    lines = [f"{o['cls']} {o['dist']:.1f} m {o['side']}" + (" (partly hidden)" if o["occluded"] >= 1 else "")
             for o in objs if o["dist"] <= max_dist]
    return "; ".join(lines) if lines else "no road users within 60 m"


# ─── Answer parsing ──────────────────────────────────────


def _plain(text):
    return re.sub(r"[*#_`]", "", text or "")


def _section(text, start, ends):
    """Text between a header and the first of the following headers (case-insensitive)."""
    t = _plain(text)
    m = re.search(re.escape(start), t, re.I)
    if not m:
        return ""
    rest = t[m.end():]
    cut = len(rest)
    for e in ends:
        m2 = re.search(re.escape(e), rest, re.I)
        if m2:
            cut = min(cut, m2.start())
    return rest[:cut].strip(" :\n")


def _items(section):
    lines = [re.sub(r"^\s*(\d+[.)]|[-•])\s*", "", ln).strip() for ln in section.splitlines()]
    return [ln for ln in lines if ln]


def top_hazard_and_ranking(text, prompt_type):
    """(top hazard, hazard ranking) as plain text, taken from an answer."""
    if prompt_type == "full_analysis":
        items = _items(_section(text, "HAZARD ASSESSMENT", ["DRIVING RECOMMENDATION"]))
        return (items[0] if items else ""), "\n".join(items)
    if prompt_type == "hazard_only":
        t = _plain(text)
        fields = []
        for key in ("HAZARD", "LOCATION", "SEVERITY"):
            m = re.search(rf"^\s*{key}:\s*(.+)$", t, re.I | re.M)
            if m:
                fields.append(f"{key}: {m.group(1).strip()}")
        return " | ".join(fields), ""
    if prompt_type == "depth_aware":
        ranked = _items(_section(text, "PROXIMITY-RANKED HAZARDS", ["PRIMARY THREAT", "SAFE-DISTANCE"]))
        primary = _items(_section(text, "PRIMARY THREAT", ["SAFE-DISTANCE"]))
        top = primary[0] if primary else (ranked[0] if ranked else "")
        return top, "\n".join(ranked)
    return "", ""


# ─── Running ─────────────────────────────────────────────


def _done_keys(jsonl_path):
    done = set()
    if os.path.exists(jsonl_path):
        with open(jsonl_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["frame"], r["condition"]))
    return done


def run_evaluation(model, processor, paths, out_dir="outputs/eval", frames=FRAMES_DEFAULT,
                   conditions=CONDITIONS, overlay_radius=2):
    """
    Run every condition on every frame and append each answer to out_dir/raw_outputs.jsonl.

    Already finished (frame, condition) pairs are skipped, so the run can be resumed after a
    disconnect. Overlays are saved to out_dir/overlays/<frame>.png.
    """
    import torch
    from PIL import Image

    from src.scene_analyzer import analyze_scene
    from src.visualization import create_lidar_overlay

    os.makedirs(os.path.join(out_dir, "overlays"), exist_ok=True)
    jsonl_path = os.path.join(out_dir, "raw_outputs.jsonl")
    done = _done_keys(jsonl_path)
    total = len(frames) * len(conditions)
    n = len(done)

    for fid in frames:
        img_path = os.path.join(paths["images"], f"{fid}.png")
        rgb = Image.open(img_path).convert("RGB")
        overlay_path = os.path.join(out_dir, "overlays", f"{fid}.png")
        if not os.path.exists(overlay_path):
            create_lidar_overlay(img_path, os.path.join(paths["velodyne"], f"{fid}.bin"),
                                 os.path.join(paths["calib"], f"{fid}.txt"),
                                 save_path=overlay_path, radius=overlay_radius)
        overlay = Image.open(overlay_path).convert("RGB")

        for cond, mode, source in conditions:
            if (fid, cond) in done:
                continue
            res = analyze_scene(overlay if source == "overlay" else rgb, model, processor, mode,
                                return_details=True)
            record = {"frame": fid, "condition": cond, "mode": mode, "input": source, **res}
            with open(jsonl_path, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
            print(f"[{n}/{total}] {fid} {cond:<20} format ok: {res['valid']} "
                  f"(first try {res['valid_first']}, attempts {res['attempts']}) {res['seconds']:.1f} s")
            torch.cuda.empty_cache()
    return jsonl_path


def load_results(jsonl_path):
    with open(jsonl_path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ─── Scoring ─────────────────────────────────────────────


def soc_table(records, conditions=CONDITIONS, recheck=True):
    """
    Structured Output Compliance per condition: answers that pass the format check, as counts.

    With recheck=True the stored answers are checked again with the current check_format, so
    the counts always follow the code in this repository.
    """
    table = OrderedDict()
    for cond, mode, _ in conditions:
        rows = [r for r in records if r["condition"] == cond]
        ok = sum(check_format(r["text"], mode)[0] if recheck else r["valid"] for r in rows)
        table[cond] = {"n": len(rows), "valid": int(ok),
                       "valid_first_try": int(sum(r["valid_first"] for r in rows)),
                       "retried": int(sum(r["attempts"] > 1 for r in rows))}
    return table


def _thumb_b64(path, width=900):
    from PIL import Image

    img = Image.open(path).convert("RGB")
    img.thumbnail((width, width))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def write_judging_sheet(records, label_dir, out_dir="outputs/eval", image_dir=None):
    """
    Write judging_sheet.csv (to fill in) and judging.html (to read while judging).

    The sheet lists frames in order and, within a frame, the judged conditions in a fixed order.
    """
    by_key = {(r["frame"], r["condition"]): r for r in records}
    frames = sorted({r["frame"] for r in records})
    modes = {c: m for c, m, _ in CONDITIONS}
    csv_path = os.path.join(out_dir, "judging_sheet.csv")
    html_parts = ["<html><head><meta charset='utf-8'><title>Chapter 8 judging</title>",
                  "<style>body{font-family:sans-serif;max-width:1100px;margin:auto}"
                  "pre{white-space:pre-wrap;background:#f4f4f4;padding:6px}"
                  "td{vertical-align:top;padding:4px}</style></head><body>",
                  "<h1>Chapter 8: answers to judge</h1><pre>" + html.escape(JUDGING_RULES) + "</pre>"]

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "condition", "ground_truth", "model_top_hazard", "model_ranking",
                    "hia", "proximity_order", "notes"])
        for fid in frames:
            gt = format_ground_truth(load_kitti_labels(os.path.join(label_dir, f"{fid}.txt")))
            html_parts.append(f"<hr><h2>Frame {fid}</h2><p><b>Ground truth:</b> {html.escape(gt)}</p>")
            if image_dir:
                html_parts.append(f"<img width='100%' src='data:image/jpeg;base64,"
                                  f"{_thumb_b64(os.path.join(image_dir, fid + '.png'))}'>")
            overlay = os.path.join(out_dir, "overlays", f"{fid}.png")
            if os.path.exists(overlay):
                html_parts.append(f"<img width='100%' src='data:image/jpeg;base64,{_thumb_b64(overlay)}'>")
            for cond in JUDGED:
                r = by_key.get((fid, cond))
                if r is None:
                    continue
                top, ranking = top_hazard_and_ranking(r["text"], modes[cond])
                w.writerow([fid, cond, gt, top, ranking, "", "fill" if cond in RANKED else "n/a", ""])
                html_parts.append(f"<h3>{cond}</h3><p><b>Top hazard:</b> {html.escape(top)}</p>"
                                  f"<details><summary>Full answer</summary><pre>"
                                  f"{html.escape(r['text'])}</pre></details>")
    html_parts.append("</body></html>")
    html_path = os.path.join(out_dir, "judging.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("\n".join(html_parts))
    return csv_path, html_path


def score_judging_sheet(csv_path):
    """
    Counts from a filled judging sheet.

    Returns a dict with, per judged condition, HIA as (yes, n), and per ranked condition the
    proximity-correct ranking as (yes, n). DAG is reported as the paired comparison of
    depth_aware_overlay against full_analysis_rgb, and the overlay effect alone as
    depth_aware_overlay against its control depth_aware_rgb, each with the number of frames
    that improved and that got worse.
    """
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))

    def yes(v):
        return (v or "").strip().upper().startswith("Y")

    out = {"hia": OrderedDict(), "proximity": OrderedDict()}
    prox = {}
    for cond in JUDGED:
        rs = [r for r in rows if r["condition"] == cond]
        out["hia"][cond] = (sum(yes(r["hia"]) for r in rs), len(rs))
    for cond in RANKED:
        rs = [r for r in rows if r["condition"] == cond]
        prox[cond] = {r["frame"]: yes(r["proximity_order"]) for r in rs}
        out["proximity"][cond] = (sum(prox[cond].values()), len(rs))

    def paired(a, b):
        frames = sorted(set(prox[a]) & set(prox[b]))
        better = sum(prox[a][fr] and not prox[b][fr] for fr in frames)
        worse = sum(prox[b][fr] and not prox[a][fr] for fr in frames)
        return {"frames": len(frames), "improved": better, "got_worse": worse,
                "gain": sum(prox[a][fr] for fr in frames) - sum(prox[b][fr] for fr in frames)}

    out["dag_overlay_vs_full_rgb"] = paired("depth_aware_overlay", "full_analysis_rgb")
    out["overlay_vs_same_prompt_rgb"] = paired("depth_aware_overlay", "depth_aware_rgb")
    return out
