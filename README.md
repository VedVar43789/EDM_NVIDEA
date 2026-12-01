# Steering Diffusion Models: EDM Reproduction and Classifier-Free Guidance Analysis on CIFAR-10 and MNIST

**Author:** Vedant Vardhaan, DSC 180A Section D32, UCSD, Fall 2026
**Mentor:** Prof. Yusu Wang

## Overview

This repository holds the Quarter 1 capstone for DSC 180A. It now contains two pieces of work.

The first is the November 6 checkpoint. That part studies the EDM paper (Karras et al., NeurIPS 2022) and classifier-free guidance (CFG). Experiments use the NVIDIA pretrained EDM models on CIFAR-10 and a small class-conditional U-Net on MNIST. Sampling covers the unconditional and class-conditional settings, followed by a sweep over the guidance weight w. Recorded metrics include label accuracy, FID, and per-class FID.

The second is a replication of NA-RFM on CIFAR-10 (Wang, Belkin, and Wang, ICML 2026). I did this for the November 4 assignment and included it in the December 4 Q1 final. It steers an OpenAI improved DDPM checkpoint with noise alignment and recursive feature machines, and compares five sampling settings against Table 2 of that paper.

For Quarter 2, after a meeting with Prof. Yusu Wang, our team is pivoting from image steering to continuous diffusion for text generation. The EDM design-space view transfers directly to the continuous embedding space used by methods like Diffusion-LM, DiffuSeq, and CDCD.

## Quick Start

1. Install dependencies: `pip install -r requirements.txt`
2. Open `notebooks/cifar10_edm_lab.ipynb` on a GPU runtime and run every cell top to bottom (about 1 hour on an NVIDIA A100 using Google Colab Pro).
3. Open `notebooks/guidance_mnist.ipynb` on CPU or GPU and run every cell top to bottom (about 60 to 75 minutes on CPU, 10 to 20 minutes on GPU).
4. Open `notebooks/narfm_cifar10_starter-2.ipynb` on a Colab GPU and run every cell top to bottom (about 5 hours on a Tesla T4, often across more than one session).
5. All figures export to `figures/`, metrics write to `results/`, and generated samples cache in `outputs/`.
6. Compile the report at `report/main.tex` to produce the submission PDF.

## Repository Structure

| Path | Contents |
| --- | --- |
| `notebooks/` | Lab notebooks: `cifar10_edm_lab.ipynb` and `guidance_mnist.ipynb` |
| `notebooks/narfm_cifar10_starter-2.ipynb` | NA-RFM replication on CIFAR-10 for the December 4 final |
| `scripts/` | Optional helper scripts used outside the notebooks |
| `figures/` | Plots and sample grids exported for the report |
| `figures/NARFM/` | NA-RFM sample grids and the offline-parts figure |
| `results/` | Metric files written by the notebooks, including CFG sweep JSON |
| `results/narfm_summary.json` | Accuracy, FID, time per image, and RFM AUC from the five NA-RFM settings |
| `report/` | LaTeX source `main.tex` and the compiled PDF `main.pdf` |
| `downloads/` | Auto-created by notebooks for pretrained weights and data (~720 MB) |
| `outputs/` | Auto-created by notebooks for cached generated samples |
| `README.md` | Project overview, setup, data notes, and the figure map |
| `NOTES.md` | Predictions, discussion notes, and open questions |
| `requirements.txt` | Python dependencies |
| `LICENSE` | MIT license |

## Setup

**Requirements:**

- Python 3.10 or later
- A CUDA 11 or later GPU for CIFAR-10 training (A100, T4, or equivalent)
- CPU is sufficient for MNIST (GPU recommended for speed)
- About 2 GB free disk space for downloads and cached outputs

**Install:**

```
pip install -r requirements.txt
```

**Tested platform:** Google Colab Pro with A100 runtime. DSMLP GPU containers should also work.

## Data

**CIFAR-10:** 50,000 training and 10,000 test images, 32x32 RGB, 10 balanced classes. Auto-downloaded from the Hugging Face mirror on first run. If `cifar-10-python.tar.gz` is already in `downloads/`, that copy is used instead.

**MNIST:** 60,000 training images, 28x28 grayscale, 10 balanced classes. Auto-downloaded by the MNIST notebook on first run.

**Pretrained weights (auto-downloaded, hash-checked):**

- NVIDIA EDM CIFAR-10 unconditional and conditional checkpoints
- CIFAR-10 Inception features reference
- CIFAR-10 ResNet-56 classifier (chenyaofo/pytorch-cifar-models)
- Inception-v3 FID detector
- Course MNIST U-Net generator and digit evaluator

Total download size: about 720 MB. Interrupted downloads resume on rerun.

## Reproducing Figures and Tables

Every figure and table in `report/main.pdf` is produced by running the two notebooks top to bottom. Save displayed figures into `figures/` as noted.

**CIFAR-10 Notebook (`notebooks/cifar10_edm_lab.ipynb`):**

| Item | Content | Section | Output |
| --- | --- | --- | --- |
| Figure 1 | Unconditional CIFAR-10 samples | Part 1 | `figures/uncond_grid.png` |
| Figure 2 | Denoiser trajectory, unconditional | Part 1 | `figures/uncond_trajectory.png` |
| Figure 3 | Conditional samples, one class per row | Part 2 | `figures/cond_grid.png` |
| Figure 4 | CFG trajectory, w=1 vs w=4 | Part 3, "Your turn" cell | `figures/cfg_trajectory_w1.png`, `figures/cfg_trajectory_w4.png` |
| Table 1 | CFG metrics per w | Part 5 | `results/cfg_sweep_n1000.json` |
| Figure 5 | CFG sweep plot: accuracy, FID, FID_class vs w | Part 5 | `figures/cfg_sweep.png` |
| Figure 6 | Training loss and FID across snapshots | Part 6 | `figures/training_loss_fid.png` |
| Figure 7 | Nearest training image comparison | Part 6 | `figures/nearest_100.png`, `figures/nearest_1000.png` |

**MNIST Notebook (`notebooks/guidance_mnist.ipynb`):**

| Item | Content | Section | Output |
| --- | --- | --- | --- |
| Figure 8 | MNIST CFG grid across w (target digit 3, seed 42) | Part 3, "Your comparison" cell | `figures/mnist_your_w_sweep.png` |
| Table 2 | MNIST target match, confidence, NFE per w | Part 3 | Printed inline, recorded in `NOTES.md` |

**Important:** the MNIST notebook writes a helper file `mnist_guidance_lab.py` next to the notebook. Run cells top to bottom so this import succeeds.

## Observed Results Reference

CIFAR-10 CFG sweep (1,000 images per w, FID against the full 50,000-image CIFAR-10 reference):

| w | Label Accuracy | FID | FID_class |
| --- | --- | --- | --- |
| 0 | 11.5% | 31.18 | - |
| 1 | 95.3% | 31.33 | 112.1 |
| 1.5 | 98.7% | 31.45 | 107.6 |
| 2 | 98.8% | 33.05 | 108.9 |
| 3 | 99.5% | 36.06 | 112.5 |
| 4 | 98.9% | 39.06 | 117.6 |

Published EDM FIDs (1.97 unconditional, 1.79 class-conditional) use 50,000 samples per setting and are not directly comparable to these.

## NA-RFM Replication on CIFAR-10

### Overview

This section replicates Wang, Belkin, and Wang, General and Efficient Steering of Diffusion Models (ICML 2026). I used the public na-rfm code together with Training-Free Guidance to steer an OpenAI improved DDPM checkpoint on CIFAR-10. The run follows Table 2 of that paper at 256 images per class, which is the scale the November 4 assignment asked for. The notebook in the repo is `notebooks/narfm_cifar10_starter-2.ipynb`.

### Quick lookup

NA-RFM steers a frozen diffusion model toward a requested class. Nothing in the U-Net is retrained. The checkpoint CFG experiments mix two neural denoisers. This method builds the class signal outside the network and injects it only while sampling.

It does that in two stages, on different parts of the noise schedule.

**Noise alignment** runs in the early, high-noise steps. It is the same CFG mix as in the checkpoint, but the two guesses come from Gaussian denoisers, not from a second network. One Gaussian is PCA on images of the requested class (5,000 images, 1,000 directions). The other is PCA on all 50,000 training images. A weight lambda pushes the sample from the all-data guess toward the class guess. In the replication that push is on while sigma is at least 3.33, which is sampler steps 0 to 50. Lambda 3 is the milder push. Lambda 8 is the stronger one.

**RFM steering** runs in the later steps. One block of the U-Net (input block 9) turns the noisy image into a feature vector. A recursive feature machine, fit once offline, finds a direction in that feature space that separates the requested class from the other nine. At sample time the features are shifted along that direction, and CFG is applied again with scale s = 2. The direction is fit at a light noise level, sigma about 0.21 (model step t = 60), with a Laplace kernel. AUC on held-out images is the check that the direction actually separates the class. Cars are the easiest (0.969) and cats are the hardest (0.852).

The five rows pull those pieces apart:

| Setting | What is turned on |
| --- | --- |
| Unguided | Neither. Plain DDIM from the frozen checkpoint. Accuracy should sit near chance, 10 percent. |
| Noise alignment only, lambda=3 | Early Gaussian CFG, mild. No RFM. |
| Noise alignment only, lambda=8 | Same window, stronger push. No RFM. |
| RFM only | Feature-direction steering at every step. No noise alignment. |
| NA-RFM | Both. Noise alignment early (lambda=3), RFM while sigma is between 0.01 and 11.69. |

Reading the table in that order is the point of the replication. Unguided is the floor. Noise alignment alone should climb with lambda and then stall. RFM alone should jump near the ceiling. NA-RFM is the paper full method, and on my T4 run it landed at 96.0 percent accuracy, next to RFM only at 96.3 percent.

### Setup

Open `notebooks/narfm_cifar10_starter-2.ipynb` on a Google Colab GPU runtime and run the cells from top to bottom. The notebook installs two pinned checkouts on its own:

- na-rfm at commit `8e9619bc6735b03d73056bfdc13dd3659b96e127` (https://github.com/isotrivial/na-rfm)
- Training-Free Guidance (TFG) at commit `f8d17f3ec2f0e7377dedf7b7bc62fad15f36cb77` (https://github.com/YWolfeee/Training-Free-Guidance)

Before any measurement, the notebook applies two code fixes:

1. `repro/evaluate_saved_samples.py` in na-rfm loads CIFAR-10 under the old Hugging Face name `cifar10`, which the current `datasets` library rejects. The notebook points that load at `uoft-cs/cifar10`.
2. `evaluations/utils/torch_sqrtm.py` in TFG imports a private SciPy function that fails on SciPy 1.16 unless another module loads first. The notebook adds `import scipy.linalg._matfuncs_sqrtm` before that private import.

### Data and model

The sampler uses the OpenAI improved DDPM CIFAR-10 checkpoint `openai_cifar10.pt` (210 MB, MD5 `2754c3e3c778ef6e0ab98e8aacaefaf9`). The notebook downloads it with gdown from the TFG shared Google Drive folder and checks the hash. CIFAR-10 images come from Hugging Face `uoft-cs/cifar10` (about 140 MB). The FID reference is the NVLabs CIFAR-10 feature file. Total downloads are about 700 MB, and the hashes are checked on first run.

### Runtime

I tested this on Google Colab Pro with a Tesla T4. The full replication took about 5 hours of wall-clock time, spread across several sessions on November 29 and November 30. Mount Google Drive and use the backup and restore helpers in the notebook. A dropped session then keeps every class that already finished.

### Reproducing Figures and Tables

| Item | Content | Notebook Section | Output File |
| --- | --- | --- | --- |
| Figure NARFM-1 | Mean image and PCA directions for airplane and cat | Section 5a | `figures/NARFM/offline_parts.png` |
| Table NARFM-1 | RFM AUC per class on held-out validation | Section 5a | Printed in the notebook, also in `results/narfm_summary.json` |
| Figure NARFM-2 | Unguided sample grid | Section 5b-1 | `figures/NARFM/grid_unguided.png` |
| Figure NARFM-3 | Noise alignment only, lambda = 3 | Section 5b-2 | `figures/NARFM/grid_na_lambda3.png` |
| Figure NARFM-4 | Noise alignment only, lambda = 8 | Section 5b-3 | `figures/NARFM/grid_na_lambda8.png` |
| Figure NARFM-5 | RFM only sample grid | Section 5b-4 | `figures/NARFM/grid_rfm_only.png` |
| Figure NARFM-6 | NA-RFM sample grid | Section 5b-5 | `figures/NARFM/grid_na_rfm.png` |
| Table NARFM-2 | Accuracy, FID, and time for the five settings | Section 5c | `results/narfm_summary.json` |

### Observed Results

256 images per class, 100 DDIM steps, seeds 0 to 255. Accuracy uses a ConvNeXt-Tiny evaluator. FID is per-class FID against 6,000 real CIFAR-10 images. Time is seconds per image on a T4.

| Setting | Accuracy | FID | Time (s/img, T4) |
| --- | --- | --- | --- |
| Unguided | 10.0% | 157.76 | 0.57 |
| Noise alignment only, lambda=3 | 61.9% | 91.01 | 0.35 |
| Noise alignment only, lambda=8 | 80.0% | 111.02 | 0.35 |
| RFM only | 96.3% | 95.05 | 0.72 |
| NA-RFM | 96.0% | 93.48 | 0.62 |

### Comparison with the paper

The accuracy ordering matches Table 2. Unguided sits at chance, noise alignment alone climbs as lambda grows, and RFM only and NA-RFM both land near the ceiling. NA-RFM reaches about 96 percent here. At the same 256 images per class, the paper reports 97.9 percent for NA-RFM (Figure 7) and 94.3 percent for RFM only (Figure 8). My numbers, 96.0 percent and 96.3 percent, sit close to those.

FID is not a direct comparison. The paper uses 2,048 images per class and reports FID roughly between 15 and 40. This run uses 256 images per class, and that smaller count pushes FID up into the 90 to 160 range. One small difference remains. In these runs RFM only is slightly ahead of NA-RFM (96.3 percent versus 96.0 percent), while the paper has NA-RFM slightly ahead. At this sample count that gap is within seed noise.

## Report

Source: `report/main.tex`. Compiled PDF: `report/main.pdf`.

To compile locally:

```
cd report
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Overleaf compiles the report directly without the local commands.

## References

- Karras, T., Aittala, M., Aila, T., and Laine, S. Elucidating the Design Space of Diffusion-Based Generative Models. NeurIPS 2022. https://arxiv.org/abs/2206.00364
- NVIDIA EDM code: https://github.com/NVlabs/edm
- Ho, J., and Salimans, T. Classifier-Free Diffusion Guidance. NeurIPS 2021 Workshop on Deep Generative Models.
- CIFAR-10 ResNet-56 classifier: https://github.com/chenyaofo/pytorch-cifar-models
- Wang, Belkin, and Wang. General and Efficient Steering of Diffusion Models. ICML 2026. https://arxiv.org/abs/2602.11395
- na-rfm code: https://github.com/isotrivial/na-rfm
- Training-Free Guidance code: https://github.com/YWolfeee/Training-Free-Guidance

## Contribution Statement: Human and AI

This project was carried out by Vedant Vardhaan with mentorship from Prof. Yusu Wang. AI assistants (primarily Claude) were used throughout as a working tool. The sections below summarize the split; a longer appendix with specific prompts, outputs, and verification steps is included at the end of the report.

**My own work:**

- Running every experiment end to end on Google Colab A100 (CIFAR-10 and MNIST notebooks)
- Running the NA-RFM replication end to end on a Colab T4 across November 29 and November 30, including the offline parts, the five sampling settings, and the metric table for the December 4 final
- Writing the Part 3 and Part 6 cells that the notebooks ask students to fill in
- Interpreting every figure and table, writing all answers to notebook questions in my own words
- Deciding what the report should argue and in what order
- Writing the first-pass of every section (abstract, intro, data, results, takeaways) based on my own reading of the EDM paper and the course slides
- Taking initiative to set up a meeting with Prof. Yusu Wang this week to discuss the Q2 project direction, which led to the pivot from image steering to continuous diffusion for text generation
- Reviewing every AI output for accuracy and rewriting anything that did not match what I actually did

**Where AI assisted:**

- Breaking down the assignment PDF and course page into a concrete timeline and deliverable list
- Producing quick plain-language summaries of the EDM paper, Diffusion-LM, DiffuSeq, and CDCD so I could scope the Q2 reading without reading all four end to end on day one
- Debugging notebook errors and explaining what cells were doing step by step
- Restructuring my draft prose into tighter sections, fixing LaTeX issues (citations rendering as "?", figure path mismatches, subcaption layout)
- Drafting the README structure, the AI use appendix format, and the NOTES.md scaffolding
- Rephrasing sections of the report into more natural, concise language once I had written the first-pass content
- Drafting the per-class sampling loops, the Drive backup helpers, and the NA-RFM section of this README. I ran every cell and kept only output that matched the notebook

**Verification I did on AI output:**

- Every number in the report (accuracies, FID values, loss values) was copied directly from my own notebook runs, not from an AI estimate
- Every claim about what EDM, CFG, or the three Q2 papers do was cross-checked against the actual paper or the course slides
- Every code cell AI drafted was executed before accepting it
- Every citation key in `reference.bib` was checked against the real paper on arXiv or the publication venue

## License

MIT. See `LICENSE`.