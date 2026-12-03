<div align="center">

#  VLM-LiDAR-Camera-ADAS-Perception

### Zero-Shot Autonomous Driving Scene Understanding with Vision Language Models

**A multi-modal perception system that uses a pre-trained Vision Language Model to analyze driving scenes from camera and LiDAR data, with no training, annotation or fine-tuning. Chapter 8 of the thesis evaluates it on ten KITTI frames; the answers and scores are in [`results/ch8`](results/ch8).**

---

</div>

##  Demo

### RGB Scene Analysis

The model analyzes raw camera images, identifying road users, assessing hazards, and recommending driving actions in a single forward pass.

<div align="center">
<img src="outputs/examples/vlm_adas_demo.gif" alt="VLM ADAS Demo" width="900"/>
</div>

<br/>

### Camera + LiDAR Fusion Analysis

LiDAR point clouds projected onto camera images as depth-colored overlays. The VLM uses this fused view to estimate distances and prioritize hazards.

<div align="center">
<img src="outputs/examples/vlm_adas_lidar_demo.gif" alt="VLM LiDAR Demo" width="900"/>
</div>

> The GIFs and showcase images on this page were made with an earlier version of the code, which drew the
> LiDAR overlay with a continuous colour map and used shorter prompts. The current code draws the overlay in
> the three colours that the prompts describe and uses the prompts of Chapter 8 of the thesis (see
> [Prompt Engineering](#prompt-engineering) and [Reproducing the Chapter 8 evaluation](#reproducing-the-chapter-8-evaluation)).

---

##  Example outputs

The examples in this section were produced by an earlier version of the code and show single answers. They are not the evaluation; for that, see [`results/ch8`](results/ch8).

### Scene Analysis: RGB Input

The VLM receives a raw driving image and produces structured perception output: scene context, detected objects with positions, hazard severity ranking, and a driving recommendation.

<div align="center">
<img src="outputs/examples/showcase_rgb_analysis_1.png" alt="RGB Analysis 1" width="950"/>
</div>

<br/>

<div align="center">
<img src="outputs/examples/showcase_rgb_analysis_2.png" alt="RGB Analysis 2" width="950"/>
</div>

<br/>

### Scene Analysis: Camera + LiDAR Fusion

Three-panel view: Front Camera (RGB) | RGB + LiDAR Depth Overlay | VLM Analysis. Depth colors encode distance, where blue is close (0-10m), green is mid-range (10-25m), and red is far (25-50m). The prompts explain these colours to the model. Whether the model actually uses them is tested in Chapter 8 of the thesis: on ten KITTI frames it did not (see [`results/ch8`](results/ch8)).

<div align="center">
<img src="outputs/examples/showcase_lidar_fusion_1.png" alt="LiDAR Fusion 1" width="950"/>
</div>

<br/>

<div align="center">
<img src="outputs/examples/showcase_lidar_fusion_2.png" alt="LiDAR Fusion 2" width="950"/>
</div>

---

##  Why This Project?

Traditional ADAS perception pipelines require thousands of annotated images, weeks of training, and task-specific architectures. This project takes a different approach:

| | Traditional Pipeline | This Project |
|:---|:---:|:---:|
| **Training Data** | Thousands of labeled images | **Zero annotations** |
| **Model Training** | Task-specific, weeks of GPU time | **Pre-trained VLM, zero-shot** |
| **Architecture** | Separate model per task | **One model, multiple capabilities** |
| **Setup Time** | Weeks | **Minutes** |
| **Output Format** | Fixed categories | **Free-form natural language** |

---

##  Architecture
```
┌────────────────────────────────────────────────────────────────────┐
│                       Input Pipeline                               │
│                                                                    │
│   KITTI Camera (RGB) ─────┐                                        │
│                            ├──► Preprocessing ──┐                  │
│   KITTI LiDAR (Velodyne) ─┘                     │                  │
│       │                                         ▼                  │
│       ├──► Depth Projection ──► RGB+Depth ──► VLM Engine           │
│       │    (P2 × R0 × Tr)      Overlay       (LLaVA-1.6-Mistral   │
│       │                                       7B, 4-bit NF4)      │
│       └──► BEV Generation ──► Bird's Eye          │               │
│                                View                ▼               │
│                                           Structured Output        │
│                                            ├─ Scene Context        │
│                                            ├─ Object Detection     │
│                                            ├─ Hazard Assessment    │
│                                            └─ Drive Recommendation │
└────────────────────────────────────────────────────────────────────┘
```

---

##  Key Features

- **Zero-Shot Scene Analysis.** No training or annotations needed. The pre-trained VLM understands driving scenes using ADAS-specific prompts.

- **Camera-LiDAR Fusion.** Velodyne 3D points projected onto 2D images via KITTI calibration (P2, R0_rect, Tr_velo_to_cam), creating depth-aware inputs.

- **Bird's Eye View.** Top-down LiDAR representation for spatial awareness (40m × 40m, 0.1m resolution).

- **Multi-Prompt Pipeline.** Four specialized modes: full analysis, hazard-only, depth-aware, and object counting.

- **4-bit Quantization.** NF4 quantization via bitsandbytes; the loaded model takes 4.3 GB of GPU memory on a T4, and generation needs somewhat more.

- **CI/CD.** Webhook-triggered Jenkins pipeline with automated testing and Docker Hub publishing. See the [CI/CD section](#cicd-pipeline) below.

---

##  Quick Start

The demo ships with 5 bundled sample scenes in `data/sample_scenes`, so every option below runs out of the box on a fresh clone with no dataset download required. The default model (**LLaVA-1.6-Mistral-7B**) is open access and needs no login.

### Option 1: Google Colab (Recommended, Free GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VasuTammisetti/VLM-LiDAR-Camera-ADAS-perception/blob/main/notebooks/vlm_adas_demo.ipynb)

### Option 2: Local (RTX 2070+ / 8GB VRAM)
```bash
git clone https://github.com/VasuTammisetti/VLM-LiDAR-Camera-ADAS-perception.git
cd VLM-LiDAR-Camera-ADAS-perception

python -m venv venv
source venv/bin/activate          # Linux/Mac
venv\Scripts\activate             # Windows

pip install -r requirements.txt

# Runs LLaVA on the 5 bundled sample scenes (no login, no dataset needed)
python run_demo.py --num_scenes 5
```

To run on the full KITTI dataset, place your data here before running:
```
data/image_2/    # left camera .png files
data/velodyne/   # Velodyne .bin point clouds
data/calib/      # calibration .txt files
```

### Option 3: Docker (Pre-built image on Docker Hub)
```bash
# Pull the latest CI-built image
docker pull tammisetti/vlm-adas-app:latest

# Or use docker-compose for local builds
docker compose run inference      # GPU inference
docker compose run test           # Unit tests (no GPU)
docker compose run lint           # Code linting
```

---

## Project Structure
```
VLM-LiDAR-Camera-ADAS-perception/
├── notebooks/
│   ├── vlm_adas_demo.ipynb    # Colab walkthrough
│   └── ch8_evaluation.ipynb   # Colab notebook that produces the Chapter 8 numbers
├── src/
│   ├── config.py              # Environment-aware data paths (with sample fallback)
│   ├── model_loader.py        # VLM loading with 4-bit quantization
│   ├── scene_analyzer.py      # Preamble, four prompt modes, format checks, inference with one retry
│   ├── visualization.py       # LiDAR projection, three-colour depth overlay, BEV, result display
│   └── evaluation.py          # Chapter 8 evaluation: run, SOC counts, judging sheet, scoring
├── evaluate_ch8.py            # CLI for the Chapter 8 evaluation (run / sheet / score)
├── tests/                     # GPU-free unit tests
├── docker/                    # GPU + CI Dockerfiles
├── outputs/examples/          # Demo GIFs and showcase images
├── data/sample_scenes/        # Bundled sample KITTI frames
├── Jenkinsfile                # CI/CD pipeline
├── docker-compose.yml         # Multi-service orchestration
├── run_demo.py                # CLI entry point
└── generate_demo_gif.py       # Demo GIF generator
```

---

##  Prompt Engineering

Transforming a general-purpose VLM into an ADAS perception system through prompt design:

Every prompt starts with the same system preamble, which sets the role, asks for the structured format only,
and explains the overlay colours. One of four task prompts follows. The full text of all of them is in
[`src/scene_analyzer.py`](src/scene_analyzer.py), and it is the text printed in Section 8.3 of the thesis.

| Mode | Purpose | Requested output | `max_new_tokens` |
|:---|:---|:---|:---:|
| `full_analysis` | Complete scene breakdown | SCENE CONTEXT, OBJECT DETECTION, HAZARD ASSESSMENT (ranked, with severity), DRIVING RECOMMENDATION | 512 |
| `hazard_only` | The single most critical hazard | HAZARD / LOCATION / SEVERITY / ACTION lines, or HAZARD: NONE + ACTION: PROCEED | 256 |
| `depth_aware` | Hazards ranked by distance, read from the overlay | PROXIMITY-RANKED HAZARDS, PRIMARY THREAT, SAFE-DISTANCE ASSESSMENT (YES / NO / UNCERTAIN) | 512 |
| `object_count` | Exhaustive enumeration | Numbered list, TOTALS per class, SCENE DENSITY | 768 |

**Decoding and format check.** Decoding is greedy (`do_sample=False`). Each answer is checked against the
structure its mode asks for (`check_format`). If the check fails, the model gets one retry with sampling at
temperature 0.1 and a fixed seed; the answer that passes is kept, and if neither passes the first answer is kept.

**Depth overlay.** LiDAR points in front of the camera are projected with P2 × R0_rect × Tr_velo_to_cam. Each
point's range from the LiDAR, d = √(x² + y² + z²), sets its colour: blue for 0-10 m, green for 10-25 m, red for
25-50 m. Points beyond 50 m are dropped. The overlay is drawn at the camera's own resolution, with no title or
colour bar, so the model sees only the scene and the points.

---

##  Models

| Model | VRAM | Speed | Quality | Notes |
|:---|:---:|:---:|:---:|:---|
| **LLaVA-1.6-Mistral-7B** (4-bit) | 4.3 GB after loading (T4) | Moderate | High | **Default.** Open access, no login |
| PaliGemma-3B (4-bit) | 3-4 GB | Fast | Good | GATED, requires HuggingFace login |

> **Note on the `--model` flag:** the default, `llava-1.6-mistral-7b`, loads LLaVA v1.6-Mistral-7B. The older value `llava-1.5-7b` loads the same model and is kept so that existing commands keep working.
>
> **PaliGemma is a gated model.** To use it, accept the license at
> [huggingface.co/google/paligemma-3b-mix-448](https://huggingface.co/google/paligemma-3b-mix-448),
> then authenticate with `huggingface-cli login` (or, in Colab,
> `from huggingface_hub import login; login()`). The default LLaVA model needs none of this.

```bash
# Default (LLaVA, open access)
python run_demo.py --num_scenes 5

# PaliGemma (after accepting the license and logging in)
python run_demo.py --model paligemma-3b --num_scenes 5
```

---

## Reproducing the Chapter 8 evaluation

Every number in Chapter 8 of the thesis comes from this procedure. The run was planned for KITTI training frames 000000 to 000019 and stopped after frame 000009 because of compute time; the thesis reports those ten frames, and their answers, judging sheet and scores are in [`results/ch8`](results/ch8).
The easiest way is the Colab notebook [`notebooks/ch8_evaluation.ipynb`](notebooks/ch8_evaluation.ipynb). From a
shell with a GPU and the data in place:

```bash
python evaluate_ch8.py run   --env colab   # 20 frames x 5 conditions; answers saved to outputs/eval/raw_outputs.jsonl
python evaluate_ch8.py sheet --env colab   # SOC counts (soc.json) + judging_sheet.csv + judging.html
python evaluate_ch8.py score               # counts from the filled judging sheet (scores.json)
```

| Condition | Prompt mode | Input |
|:---|:---|:---|
| `full_analysis_rgb` | Full Analysis | camera image |
| `hazard_only_rgb` | Hazard-Only | camera image |
| `object_count_rgb` | Object Count | camera image |
| `depth_aware_overlay` | Depth-Aware | camera image with the depth overlay |
| `depth_aware_rgb` | Depth-Aware | camera image, no overlay (control) |

- **SOC (Structured Output Compliance)** is counted by the code: answers that pass `check_format`, per condition.
- **HIA (Hazard Identification Accuracy)** and **proximity-correct ranking** are judged on the judging sheet,
  using the KITTI labels (class, distance, side) and the images. For the thesis, the judgements were drafted
  with an AI assistant and checked by the author. The rules are in
  `JUDGING_RULES` in [`src/evaluation.py`](src/evaluation.py) and are printed by the `sheet` step.
- **DAG (Depth-Awareness Gain)** compares proximity-correct ranking between `depth_aware_overlay` and
  `full_analysis_rgb`, frame by frame. The control `depth_aware_rgb` uses the same prompt without the overlay,
  so the overlay's own effect is `depth_aware_overlay` against `depth_aware_rgb`.

The run is resumable: finished answers are skipped if it is started again. `run_info.json` records the model,
library versions, GPU and decoding settings.

---

## CI/CD Pipeline

Every commit to `main` triggers a fully containerized pipeline that lints, tests, builds, and publishes a Docker image, with sub-3-second webhook latency and no manual intervention.

### Why CI/CD Matters for Sensor Fusion

ADAS perception code is safety-critical. A regression in calibration math, a broken LiDAR projection, or an untested change to the VLM prompt can degrade real-world driving decisions. This pipeline enforces a quality gate on every push:

- **Reproducibility.** Every test runs in an isolated Docker container, identical across machines, so "works on my laptop" never reaches production.
- **Regression catching.** Unit tests cover calibration math, LiDAR projection, the depth overlay, prompts and format checks, and the evaluation scoring. A broken commit gets rejected before merge.
- **Auditable history.** Every build is traceable to a Git commit, a Docker image digest, and a JUnit test report. This is important for any safety-critical software lifecycle (ISO 26262 / ASPICE alignment).
- **Fast feedback.** Webhook triggers mean developers see lint and test failures within minutes, not hours.

### Pipeline Architecture

```
                              GitHub Webhook (2s latency)
                                        │
   git push origin main ──────────────►─┘
                                        │
                                        ▼
                            ┌──────────────────────────┐
                            │   Jenkins Multi-branch   │
                            │   Pipeline (Dockerized)  │
                            └────────────┬─────────────┘
                                         │
        ┌────────────────────────────────┼────────────────────────────────┐
        ▼                                ▼                                ▼
   ┌─────────┐  ┌──────────────┐  ┌───────────┐  ┌────────────┐  ┌──────────────┐  ┌────────────┐
   │Checkout │─►│ Build Test   │─►│   Lint    │─►│   Unit     │─►│  Build App   │─►│   Push to  │
   │  SCM    │  │   Image      │  │ (flake8)  │  │   Tests    │  │    Image     │  │  Registry  │
   │  (1s)   │  │  (30s cached)│  │   (1s)    │  │ (pytest)   │  │ (production) │  │ (Docker Hub)│
   └─────────┘  └──────────────┘  └───────────┘  └────────────┘  └──────────────┘  └────────────┘
                                         │
                                         ▼
                            ┌──────────────────────────┐
                            │   tammisetti/vlm-adas-   │
                            │   app:{build_num}, latest│
                            │      (Docker Hub)        │
                            └──────────────────────────┘
```

### Live Pipeline Status

<div align="center">

#### Build #10, All Stages Green

<img src="stages-time.jpg" alt="Jenkins Pipeline All Stages Passing" width="950"/>

*Triggered by webhook 2 seconds after `git push`. End-to-end build time including Docker layer caching: about 9 minutes on the first build, about 2 minutes when cached.*

</div>

<div align="center">

#### Test Results, Build #10: 11/11 Passing in 2.4 seconds

<img src="jenkins%20all%20test%20pass.jpg" alt="Jenkins All 11 Tests Passing" width="950"/>

*Coverage across calibration, LiDAR projection, prompt validation, and model loading interfaces.*

</div>

<div align="center">

#### Test Suite Performance, Consistent Sub-3-Second Execution

<img src="test-history-vlm-adas-perception_main-6-10-distribution.png" alt="Test Duration Distribution" width="950"/>

*Build-over-build duration distribution shows stable test performance, with no flaky tests and no creeping latency.*

</div>

### What Each Stage Validates

| Stage | What It Checks | Why It Matters for Sensor Fusion |
|:---|:---|:---|
| **Checkout SCM** | Pulls exact commit from GitHub | Reproducibility. Every build is traceable to a single SHA |
| **Build Test Image** | Builds Python + PyTorch + CUDA test environment | Ensures the fusion stack installs cleanly from `requirements.txt` on every commit |
| **Lint (flake8)** | Static analysis of all `src/` code | Catches syntax errors, unused variables, and style violations before they hit production |
| **Unit Tests (pytest)** | Runs the GPU-free unit tests | Validates KITTI calibration math, point-cloud projection, the depth overlay, prompts and format checks, the retry logic (with a stand-in model), and the evaluation scoring |
| **Build App Image** | Builds the production GPU runtime image | Verifies the deployable container builds end-to-end on every commit |
| **Push to Registry** | Tags and publishes to Docker Hub | Every green commit produces a runnable, versioned artifact (`tammisetti/vlm-adas-app:{N}`) |

### Test Coverage Breakdown

```
tests/test_model_loader.py     ── model names, old alias, invalid names
tests/test_scene_analyzer.py   ── preamble, prompt modes, output lengths, format checks
tests/test_inference_mock.py   ── greedy first try and the single retry, with a stand-in model
tests/test_visualization.py    ── calibration, projection, depth zones, overlay, BEV axes
tests/test_evaluation.py       ── KITTI labels, answer parsing, SOC counts, scoring of the judging sheet
```

The screenshots above are from build #10, when the suite had 11 tests. The tests cover the non-ML logic that is
most likely to break silently: calibration, point filtering, prompts and the scoring code. They do not run the
VLM itself, so they say nothing about the quality of its answers; that is what the Chapter 8 evaluation is for.

### Tech Stack, CI/CD Layer

| Component | Tool | Purpose |
|:---|:---|:---|
| **CI Orchestration** | Jenkins LTS (in Docker) | Multi-branch Pipeline auto-discovers all branches |
| **Trigger** | GitHub Webhook + ngrok | About 2-second latency from `git push` to build start |
| **Containerization** | Docker + Docker-in-Docker | Every stage runs in an ephemeral container |
| **Static Analysis** | flake8 | Code style and unused variable detection |
| **Testing** | pytest + JUnit XML | Test results displayed natively in Jenkins UI |
| **Registry** | Docker Hub ([tammisetti/vlm-adas-app](https://hub.docker.com/r/tammisetti/vlm-adas-app)) | Public versioned artifacts |
| **Credentials** | Jenkins Credentials Manager | GitHub PAT + Docker Hub PAT (scoped, rotatable) |
| **Fallback** | 1-minute polling | Survives webhook outages without losing builds |

### Reproducing the Pipeline Locally

```bash
# Run Jenkins locally (one-time setup)
docker volume create jenkins_home
docker run -d --name jenkins \
  -p 8080:8080 -p 50000:50000 \
  -v jenkins_home:/var/jenkins_home \
  -v /var/run/docker.sock:/var/run/docker.sock \
  --restart unless-stopped \
  jenkins/jenkins:lts

# Open http://localhost:8080 and unlock with:
docker exec jenkins cat /var/jenkins_home/secrets/initialAdminPassword

# Configure: install GitHub Branch Source plugin, add a Multibranch Pipeline
# pointing at this repo, save, and the first build starts automatically.
```

The full `Jenkinsfile` is in the repo root: fully declarative, Docker-in-Docker, with `docker cp` for clean test result extraction across the container boundary.

### Engineering Choices Worth Calling Out

A few decisions that may matter:

1. **Docker-in-Docker via socket mount.** Jenkins runs in Docker but builds and runs Docker containers itself by mounting `/var/run/docker.sock`. This avoids the overhead of nested Docker but has well-known security trade-offs (acceptable for local CI; in production this would be replaced with a Kubernetes pod-per-build or rootless DinD).

2. **`docker cp` for test result extraction.** Volume-mounted test outputs don't work cleanly across the DinD boundary on Windows hosts (host-path vs container-path mismatch). The pipeline uses `docker run --name` followed by `docker cp` to extract `results.xml` reliably, regardless of the host OS.

3. **Multibranch Pipeline over single-branch.** Every branch and PR gets its own pipeline run automatically. New collaborators don't need any Jenkins configuration to get CI on their feature branches.

4. **Image cache strategy.** `Dockerfile.test` is layered so that `pip install` happens before `COPY src/`. Code changes don't invalidate the slow dependency install layer, dropping subsequent builds from about 9 minutes to about 2 minutes.

5. **Polling as a safety net.** Even with webhooks, the pipeline polls every 1 minute. If ngrok dies overnight or GitHub has a webhook outage, builds still trigger and never silently miss a commit.

---

## Technical Details

| Component | Detail |
|:---|:---|
| **LiDAR Projection** | 3D to 2D via P2 × R0_rect × Tr_velo_to_cam |
| **Depth Encoding** | Three colours by range from the LiDAR: blue (0-10 m), green (10-25 m), red (25-50 m); points beyond 50 m dropped |
| **BEV Resolution** | 40m × 40m at 0.1m per pixel |
| **Quantization** | 4-bit NF4 (about 14 GB to 4.3 GB once loaded) |
| **Dataset** | KITTI: RGB 1242×375, Velodyne 64-beam, about 120K pts/frame |
| **Inference** | Zero-shot, no training, no annotations |

---

##  Tech Stack

`Python` `PyTorch` `HuggingFace Transformers` `LLaVA` `bitsandbytes` `KITTI` `Docker` `Jenkins` `NumPy` `Matplotlib`

---

##  Roadmap

Active development. The CI/CD foundation enables rapid, safe iteration on these:

-  **FastAPI inference server.** Wrap the VLM in a REST endpoint so consumers can `POST /infer` with image + LiDAR. Makes the published Docker Hub image runnable as a service.
-  **Real-time streaming pipeline.** Redis Streams producer replaying KITTI frames at 10 Hz LiDAR rate, with a consumer calling the inference endpoint and a live visualizer (Streamlit / rerun.io).
-  **VLA action mode.** Extend the prompt suite to output executable driving actions (decelerate, lane-change, brake) instead of just descriptions. A lightweight Vision-Language-Action upgrade.
-  **Kubernetes manifests + Helm chart.** k3d-deployable production stack with HPA on the inference service.
-  **Prometheus + Grafana monitoring.** Inference latency p50/p95/p99, GPU utilization, request throughput.
-  **Radar modality.** Currently camera and LiDAR; a nuScenes-based extension to add radar fusion.

---

##  Author

**Vasu Tammisetti**
AI Research Engineer & Doctoral Researcher, Infineon Technologies AG, Munich
PhD: Meta-Learning for ADAS Perception, University of Granada

[![GitHub](https://img.shields.io/badge/GitHub-VasuTammisetti-181717?logo=github)](https://github.com/VasuTammisetti)

---

##  License

This project is licensed under the [MIT License](LICENSE).

---

<div align="center">

⭐ **Star this repository if you find it useful!** ⭐

</div>
