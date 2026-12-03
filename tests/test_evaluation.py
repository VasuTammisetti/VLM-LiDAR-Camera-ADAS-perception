"""Tests for the Chapter 8 evaluation helpers — no GPU required."""
import csv
import os
import tempfile

from src.evaluation import (load_kitti_labels, format_ground_truth, score_judging_sheet, soc_table,
                            top_hazard_and_ranking)


def _label_file():
    path = os.path.join(tempfile.mkdtemp(), "000000.txt")
    with open(path, "w") as f:
        f.write("Pedestrian 0.00 0 -0.20 712.40 143.00 810.73 307.92 1.89 0.48 1.20 1.84 1.47 8.41 0.01\n")
        f.write("Car 0.00 1 1.85 387.63 181.54 423.81 203.12 1.67 1.87 3.69 -16.53 2.39 58.49 1.57\n")
        f.write("DontCare -1 -1 -10 503.89 169.71 590.61 190.13 -1 -1 -1 -1000 -1000 -1000 -10\n")
    return path


def test_labels_sorted_and_dontcare_dropped():
    objs = load_kitti_labels(_label_file())
    assert [o["cls"] for o in objs] == ["Pedestrian", "Car"]
    assert objs[0]["dist"] == 8.6 and objs[0]["side"] == "right"
    assert objs[1]["side"] == "left" and objs[1]["occluded"] == 1


def test_ground_truth_text_skips_far_objects():
    text = format_ground_truth(load_kitti_labels(_label_file()))
    assert text == "Pedestrian 8.6 m right"


def test_top_hazard_parsing():
    full = ("1. Scene Context: road\n2. Object Detection: car\n3. Hazard Assessment:\n"
            "- HIGH: pedestrian crossing, right\n- LOW: parked car, left\n4. Driving Recommendation: brake")
    top, ranking = top_hazard_and_ranking(full, "full_analysis")
    assert top == "HIGH: pedestrian crossing, right"
    assert ranking.splitlines() == ["HIGH: pedestrian crossing, right", "LOW: parked car, left"]
    top, _ = top_hazard_and_ranking("HAZARD: cyclist\nLOCATION: left, near\nSEVERITY: HIGH\nACTION: slow",
                                    "hazard_only")
    assert top == "HAZARD: cyclist | LOCATION: left, near | SEVERITY: HIGH"
    depth = ("1. PROXIMITY-RANKED HAZARDS:\n1. car, BLUE, 7 m, HIGH\n2. van, RED, 30 m, LOW\n"
             "2. PRIMARY THREAT: the car at 7 m\n3. SAFE-DISTANCE ASSESSMENT: NO, too close")
    top, ranking = top_hazard_and_ranking(depth, "depth_aware")
    assert top == "the car at 7 m" and len(ranking.splitlines()) == 2


def test_soc_counts():
    recs = [{"condition": "hazard_only_rgb", "text": "HAZARD: NONE\nACTION: PROCEED", "valid": True,
             "valid_first": True, "attempts": 1},
            {"condition": "hazard_only_rgb", "text": "there is a car", "valid": False,
             "valid_first": False, "attempts": 2}]
    table = soc_table(recs)
    assert table["hazard_only_rgb"] == {"n": 2, "valid": 1, "valid_first_try": 1, "retried": 1}
    assert table["full_analysis_rgb"]["n"] == 0


def test_scoring_and_paired_gain():
    path = os.path.join(tempfile.mkdtemp(), "sheet.csv")
    rows = []
    for fr, full, dov, drgb in [("000000", "N", "Y", "Y"), ("000001", "Y", "Y", "N"), ("000002", "Y", "N", "N")]:
        for cond, val in [("full_analysis_rgb", full), ("depth_aware_overlay", dov), ("depth_aware_rgb", drgb)]:
            rows.append({"frame": fr, "condition": cond, "hia": "Y", "proximity_order": val})
        rows.append({"frame": fr, "condition": "hazard_only_rgb", "hia": "N", "proximity_order": "n/a"})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "condition", "hia", "proximity_order"])
        w.writeheader()
        w.writerows(rows)
    res = score_judging_sheet(path)
    assert res["hia"]["hazard_only_rgb"] == (0, 3)
    assert res["proximity"]["depth_aware_overlay"] == (2, 3)
    dag = res["dag_overlay_vs_full_rgb"]
    assert (dag["improved"], dag["got_worse"], dag["gain"]) == (1, 1, 0)
    ctrl = res["overlay_vs_same_prompt_rgb"]
    assert (ctrl["improved"], ctrl["got_worse"], ctrl["gain"]) == (1, 0, 1)
