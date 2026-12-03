"""
Chapter 8 evaluation in three steps.

    python evaluate_ch8.py run   --env colab     # 20 frames x 5 conditions, answers saved
    python evaluate_ch8.py sheet --env colab     # SOC counts + judging sheet and page
    python evaluate_ch8.py score                 # counts from the filled judging sheet

All outputs go to outputs/eval/ (change with --out).
"""
import argparse
import json
import os
import platform
from datetime import datetime, timezone

from src.config import get_paths
from src.evaluation import (CONDITIONS, FRAMES_DEFAULT, JUDGING_RULES, load_results,
                            run_evaluation, score_judging_sheet, soc_table, write_judging_sheet)
from src.scene_analyzer import MAX_NEW_TOKENS, RETRY_SEED, RETRY_TEMPERATURE


def stage_run(args):
    import torch
    import transformers

    from src.model_loader import MODEL_IDS, load_model, resolve_model_name

    paths = get_paths(args.env)
    os.makedirs(args.out, exist_ok=True)
    name = resolve_model_name(args.model)
    info = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": MODEL_IDS[name], "quantisation": "4-bit NF4 (bitsandbytes)",
        "decoding": {"first_try": "greedy (do_sample=False)",
                     "retry_if_format_fails": f"sampling, temperature {RETRY_TEMPERATURE}, seed {RETRY_SEED}",
                     "max_new_tokens": MAX_NEW_TOKENS},
        "frames": FRAMES_DEFAULT, "conditions": CONDITIONS,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }
    with open(os.path.join(args.out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    model, processor = load_model(name)
    run_evaluation(model, processor, paths, out_dir=args.out)


def stage_sheet(args):
    paths = get_paths(args.env)
    records = load_results(os.path.join(args.out, "raw_outputs.jsonl"))
    table = soc_table(records)
    with open(os.path.join(args.out, "soc.json"), "w") as f:
        json.dump(table, f, indent=2)
    print("\nStructured Output Compliance (answers in the requested format):")
    for cond, t in table.items():
        print(f"  {cond:<22} {t['valid']:>2}/{t['n']}   (first try {t['valid_first_try']}/{t['n']}, "
              f"retried {t['retried']})")
    csv_path, html_path = write_judging_sheet(records, paths["labels"], out_dir=args.out,
                                              image_dir=paths["images"])
    print(f"\nJudging sheet: {csv_path}\nJudging page:  {html_path}\n\n{JUDGING_RULES}")


def stage_score(args):
    res = score_judging_sheet(args.sheet or os.path.join(args.out, "judging_sheet.csv"))
    with open(os.path.join(args.out, "scores.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("\nHazard Identification Accuracy (top hazard correct):")
    for cond, (yes, n) in res["hia"].items():
        print(f"  {cond:<22} {yes:>2}/{n}")
    print("\nHazards ranked correctly by distance:")
    for cond, (yes, n) in res["proximity"].items():
        print(f"  {cond:<22} {yes:>2}/{n}")
    for key, label in [("dag_overlay_vs_full_rgb", "Depth-aware on overlay vs full analysis on RGB (DAG)"),
                       ("overlay_vs_same_prompt_rgb", "Overlay vs no overlay, same depth-aware prompt (control)")]:
        d = res[key]
        print(f"\n{label}: gain {d['gain']:+d} frames of {d['frames']} "
              f"({d['improved']} improved, {d['got_worse']} got worse)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chapter 8 evaluation")
    parser.add_argument("stage", choices=["run", "sheet", "score"])
    parser.add_argument("--env", default=None, help="colab, local, or docker")
    parser.add_argument("--model", default="llava-1.6-mistral-7b")
    parser.add_argument("--out", default="outputs/eval")
    parser.add_argument("--sheet", default=None, help="filled judging sheet (score stage)")
    args = parser.parse_args()
    {"run": stage_run, "sheet": stage_sheet, "score": stage_score}[args.stage](args)
