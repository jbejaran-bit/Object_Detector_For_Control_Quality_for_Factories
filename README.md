# OptiQC · Industrial defect detection on a CPU

Can a visual inspection system find defects with only ten reference images per category? I tested how much detection quality a smaller search index gives up in exchange for faster retrieval on a CPU.

[Inspect a bottle example](images/bottle_m16_heatmap_rank1.png) · [Static demo](demo/index.html) · [Run the demo script](src/run_demo.py) · [Read the research report](docs/Javier_Bejarano_Research_Report.pdf.pdf) · [See the benchmark](#benchmark)

![Bottle inspection example showing where the detector found an anomaly](images/bottle_m16_heatmap_rank1.png)

### How to read an inspection

The detector compares regions of a new image with a bank of features from normal examples. The heatmap highlights unusual regions. A separate pixel threshold turns the heatmap into a binary mask. The image score and its own threshold determine the overall decision.

### What changed with 8-bit compression

| Measure | Baseline | 8-bit FAISS IVF-PQ |
| --- | ---: | ---: |
| CPU retrieval time | 658 ms | 12.73 ms |
| Index memory | 450 MB | 38 MB |
| Image AUROC | 0.933 | 0.779 |

Retrieval was about **52× faster**, but image AUROC fell by **0.154**. The timing covers index retrieval alone. A deployment decision would also need end-to-end timing and a check of missed defects at the chosen threshold.

I built this prototype for my CMPSC 580 research project at Allegheny College. The experiments combine right-angle rotations and reflections, FAISS product quantization and extreme value theory for threshold selection.

## Run locally

This prototype is designed to run on **Windows, macOS, and Linux** and to use a GPU automatically if one is available, but it is explicitly designed and optimized to run on a standard CPU — no GPU needed. CI (`.github/workflows/ci.yml`, Ubuntu + Python 3.11) syntax-checks all sources and runs the unit tests in `tests/`; it does not rerun the benchmark, and Windows/macOS runs are not automatically verified. The benchmark numbers above are from the research report, not from a CI run.

**Prerequisites:** Install these two tools first if you do not already have them:
- [Git](https://git-scm.com/downloads)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (An extremely fast Python package manager written in Rust)
- Python 3.11 (the version CI tests; dependencies are pinned in `requirements.txt`)

---

### Step 1 — Clone the Repository

Open your terminal (macOS/Linux) or Git Bash / Command Prompt (Windows) and run:

```bash
git clone https://github.com/jbejaran-bit/Object_Detector_For_Control_Quality_for_Factories.git
cd Object_Detector_For_Control_Quality_for_Factories
git lfs pull   # weights/*.pth, data/*.h5 and data/*.tar are Git LFS objects;
               # without this step they are 134-byte pointer files, not data
```

---

### Step 2 — Create a Virtual Environment and Install Dependencies

Because we are using `uv`, you can create an isolated virtual environment and install all of the project requirements in a single, lightning-fast step:

```bash
uv venv --python 3.11
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
uv pip install -r requirements.txt
```

Then **activate** the environment using the command for your operating system:

| Operating System | Command |
|---|---|
| **Windows** (Command Prompt or PowerShell) | `.venv\Scripts\activate` |
| **macOS / Linux** | `source .venv/bin/activate` |

> ✅ You will know it worked when you see `(.venv)` appear at the start of your terminal prompt.
> **Keep this terminal open for all remaining steps.**

---

### Step 3 — Download the Dataset & Model Weights

**Dataset (MVTec AD):**

The evaluation code reads `data/mvtec/<category>/` (see
`src/conference_multiclass_eval.py`). This repository ships only the MVTec
licence/readme files under `data/mvtec/` — not the images. Download MVTec AD
from its official source (or the author's data mirror,
**[Project Data Repository](https://github.com/javito350/Quality_Control_Factory_Data)**,
an earlier account) and arrange it as:

```plaintext
Object_Detector_For_Control_Quality_for_Factories/
├── data/
│   └── mvtec/
│       ├── bottle/
│       │   ├── train/good/
│       │   ├── test/
│       │   └── ground_truth/
│       ├── screw/
│       └── ... (other categories)
├── src/
├── weights/
└── ...
```

**Model weights:**

`weights/calibrated_inspector.pth` is a Git LFS object in this repository
(278,782,029 bytes ≈ 266 MiB). `git lfs pull` in Step 1 downloads it; verify
the file is that size, not a 134-byte LFS pointer, before running.

> ⚠️ The system will not run without the real weights file. If you see a
> `FileNotFoundError` mentioning `calibrated_inspector.pth`, check that
> `git lfs pull` completed and the file is in `weights/`.

---

## 🚀 Usage Guide

### Command-Line Arguments

**`run_demo.py`**

| Argument | Required | Description |
|---|---|---|
| `image_path` | ✅ Yes | Path to a single image file or a folder of images |
| `--verbose` | No | Prints anomaly score and pass/fail status to the terminal. Omit for silent mode. |

**`conference_multiclass_eval.py`**

| Argument | Required | Description |
|---|---|---|
| `--pq-bits` | ✅ Yes | Quantization bit-width for FAISS IVF-PQ. Valid values: 4 or 8. Use 8 to reproduce paper results. |
| `--support-seed` | ✅ Yes | Random seed for support-set sampling. Paper uses: 111, 333, 999, 2026, 3407. |
| `--output-csv` | ✅ Yes | Path where the results CSV will be saved. |


### A. Single-Image Demo (Quickest way to verify everything works)

Run the inspection pipeline on one image. The system will print the anomaly score, pass/fail status,
and save a heatmap visualization into `presentation_results/`.

```bash
python src/run_demo.py data/mvtec/bottle/test/broken_large/000.png --verbose
```

> 📝 Substitute `data/mvtec/bottle/test/broken_large/000.png` with any valid image path from your
> downloaded dataset.

The script prints the anomaly score and threshold. Compare the output with the [example heatmap](images/bottle_m16_heatmap_rank1.png).

To run batch inference on an entire folder at once:

```bash
python src/run_demo.py data/mvtec/bottle/test/broken_large/
```

---

### B. Reproduce the Full 8-bit Deployment Evaluation

To replicate the 5-seed support-set variance analysis reported in the paper, run the evaluation
script for each of the 5 canonical random seeds:

```bash
python src/conference_multiclass_eval.py --pq-bits 8 --support-seed 111  --output-csv final_csv_exports/results_8bit_seed111.csv
python src/conference_multiclass_eval.py --pq-bits 8 --support-seed 333  --output-csv final_csv_exports/results_8bit_seed333.csv
python src/conference_multiclass_eval.py --pq-bits 8 --support-seed 999  --output-csv final_csv_exports/results_8bit_seed999.csv
python src/conference_multiclass_eval.py --pq-bits 8 --support-seed 2026 --output-csv final_csv_exports/results_8bit_seed2026.csv
python src/conference_multiclass_eval.py --pq-bits 8 --support-seed 3407 --output-csv final_csv_exports/results_8bit_seed3407.csv
```

---

### C. Aggregate Results into Final Table

After all 5 seeds have run, aggregate the CSVs into the final Markdown summary table (Mean ± SD for
Image AUROC and Pixel AUROC):

```bash
python final_csv_exports/summarize_seeded_bits8_markdown.py \
  final_csv_exports/results_8bit_seed111.csv \
  final_csv_exports/results_8bit_seed333.csv \
  final_csv_exports/results_8bit_seed999.csv \
  final_csv_exports/results_8bit_seed2026.csv \
  final_csv_exports/results_8bit_seed3407.csv
```

---

## Benchmark

Evaluated on the MVTec AD benchmark across 5 random support-set seeds under the deployed 8-bit
FAISS IVF-PQ configuration:

| Metric | Value |
|---|---|
| **Mean Image AUROC** | 0.7792 ± 0.0332 |
| **Mean Pixel AUROC** | 0.9013 ± 0.0064 |
| **Memory Footprint** | 38 MB |
| **Retrieval Latency** | 12.73 ms (CPU) |

Provenance and reproducibility: the AUROC means above aggregate exactly
from the per-seed result CSVs now committed in `final_csv_exports/`
(5 seeds x 15 categories: image AUROC 0.7792, pixel AUROC 0.9013;
originally published in the author's data repository,
javito350/Quality_Control_Factory_Data). The 38 MB / 12.73 ms figures and
the exact-search baseline (0.933 AUROC, 658 ms, 450 MB) are as reported in
`docs/Javier_Bejarano_Research_Report.pdf.pdf` and are not derivable from
the CSVs. Rerunning the 5-seed evaluation itself still needs the full
MVTec AD images plus the LFS weights above, so the underlying runs cannot
be reproduced from a plain clone alone, and CI does not verify them. The unit
tests in `tests/` cover the EVT thresholding, memory-bank validation/query,
metrics, and CSV aggregation logic on synthetic data.

---

## 🛠️ Troubleshooting

**`ModuleNotFoundError` (torch / faiss / cv2):**
Your virtual environment is not active. Close and reopen your terminal, navigate back to the project
folder, run the activate command from Step 2 again, then retry.

**`FileNotFoundError` for `calibrated_inspector.pth`:**
The model weights file is missing. Download it from the data repository in Step 3 and place it at
`weights/calibrated_inspector.pth`.

**`FileNotFoundError` for dataset images:**
The dataset is not in the right place. Re-read Step 3 and verify your folder structure matches the
tree shown there exactly.

**GPU / CUDA warnings:**
These are safe to ignore. The system automatically falls back to CPU if no GPU is detected. This is
the intended behavior for edge deployment simulation.

**`python` command not found (Windows):**
Try `python3` instead of `python`, or verify Python was added to your PATH during installation.

---

## 🛡️ Input Validation & Graceful Failures

The pipeline performs the following checks automatically before executing:

- **Weights file check:** On startup, `run_demo.py` and `conference_multiclass_eval.py` verify 
  that `weights/calibrated_inspector.pth` exists. If missing, the script exits immediately with 
  a clear `FileNotFoundError` message pointing to Step 3 of this README.
- **Image format check:** If a non-image file (e.g., `.txt`, `.csv`) is passed to `run_demo.py`, 
  the script will skip it with a warning and continue processing remaining files in the folder.
- **Dataset structure check:** If the expected `train/good/` subfolder is not found for a 
  category, the evaluator logs a warning and skips that category rather than crashing.

---

## 🧑💻 Author

**Javier Bejarano Jiménez**
Allegheny College | Computer Science and Mathematics
