# Chapter 8 results

These files are behind every number reported in Chapter 8 of the thesis: KITTI training frames 000000 to 000009, five conditions, one answer per frame and condition.

| File | Contents |
|:---|:---|
| `raw_outputs.jsonl` | The 50 model answers (10 frames x 5 conditions), with the format-check result, the number of attempts and the generation time |
| `soc.json` | Structured Output Compliance per condition, counted by `check_format` |
| `judging_sheet.csv` | Hazard identification (`hia`) and distance ranking (`proximity_order`) for every judged answer, with the KITTI ground truth and a one-line reason (`notes`) |
| `scores.json` | Counts computed from the judging sheet with `python evaluate_ch8.py score --sheet results/ch8/judging_sheet.csv --out results/ch8` |
| `run_info.json` | Model, quantisation, decoding settings, library versions and GPU of the run |

The run was planned for frames 000000 to 000019 and stopped after frame 000009 because of compute time. The two answers already generated for frame 000010 are not included.

The judgements in `judging_sheet.csv` were drafted with an AI assistant (Claude, by Anthropic) following `JUDGING_RULES` in `src/evaluation.py`, and then checked by the author against the images and the KITTI labels. The notes still start with "Draft:" to show where each reason came from.

## Summary

| Condition | Format kept (SOC) | Top hazard correct (HIA) | Hazards in distance order |
|:---|:---:|:---:|:---:|
| `full_analysis_rgb` | 5/10 | 2/10 | 0/10 |
| `hazard_only_rgb` | 10/10 | 0/10 | not asked |
| `object_count_rgb` | 0/10 | not judged | not judged |
| `depth_aware_overlay` | 1/10 | 2/10 | 1/10 |
| `depth_aware_rgb` (control) | 1/10 | 2/10 | 1/10 |

All ten Hazard-Only answers were the "HAZARD: NONE" fallback, although every frame has a road user within 50 m. The depth-aware prompt with the overlay ranked hazards correctly in one frame more than the full analysis, and the control without the overlay gave the same result, so the overlay made no measurable difference.
