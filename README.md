# Color-Controllable Image Generation via GAN-Diffusion Model

Yixin Wang · University of Waterloo · CS680 · Fall 2026

This project studies control of the green color margins, mean(G−R) and mean(G−B), at requested targets c ∈ {0, 0.1, 0.2, 0.3} on CIFAR-10. A conditional StyleGAN generator learns intermediate diffusion states. Forward diffusion constructs x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε from real training images; the GAN learns those states with adversarial and green-margin losses. At inference, the generator initializes x_t and the pretrained `google/ddpm-cifar10-32` DDPM performs **unguided** reverse diffusion from t to 0. The separate guided-DDPM baseline applies color guidance during a full reverse chain. Direct GAN generation uses a model trained on clean images.

## Environment

The recorded environment is Python 3.12.4 on Windows 11, PyTorch 2.13.0+cu126, torchvision 0.28.0+cu126, and an NVIDIA GeForce RTX 2070 with Max-Q Design. Install the recorded dependencies in a separate environment:

```bash
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -r requirements.txt
```

The original environment record and full package listing are in `results/training/environment.json` and `results/training/package_versions.txt` (the latter retains its original UTF-16 encoding). No package versions were upgraded for submission. CUDA is required by the original clean-GAN training and guidance-refinement scripts; comparable timing requires the original GPU/software. Evaluation downloads CIFAR-10 and the pretrained DDPM/metric networks when needed; those caches are excluded from Git.

## Download checkpoints and saved tensors

Download the assets from [the submission release](https://github.com/wangyixin2013/cs680-final-project/releases/tag/submission-2026):

| Asset | Contents |
|---|---|
| [selected-generator-weights.zip](https://github.com/wangyixin2013/cs680-final-project/releases/download/submission-2026/selected-generator-weights.zip) | Exactly 25 distinct selected generator state dictionaries, in their seven original weight directories. |
| [experimental-samples.zip](https://github.com/wangyixin2013/cs680-final-project/releases/download/submission-2026/experimental-samples.zip) | The 384 paired hybrid initial/final samples, 64 direct GAN samples, 64 standard DDPM samples, 64 final guided samples, and all 32 pilot conditions (four images each), with original tensors and metadata. |
| [prerefinement-inputs.zip](https://github.com/wangyixin2013/cs680-final-project/releases/download/submission-2026/prerefinement-inputs.zip) | Original manifests, selections, pilot CSVs, pre-refinement summaries, and the three replaced guided conditions (48 images), preserving the inputs needed by `refine_guidance.py` and the original comparison. |
| [asset-inventory.json](https://github.com/wangyixin2013/cs680-final-project/releases/download/submission-2026/asset-inventory.json) / [SHA256SUMS.txt](https://github.com/wangyixin2013/cs680-final-project/releases/download/submission-2026/SHA256SUMS.txt) | Exact archive member paths, byte sizes, and SHA-256 checksums. |

With GitHub CLI installed, run these commands **from the repository root**:

```bash
gh release download submission-2026 --repo wangyixin2013/cs680-final-project --pattern selected-generator-weights.zip --pattern experimental-samples.zip --pattern prerefinement-inputs.zip --pattern asset-inventory.json --pattern SHA256SUMS.txt
python -m zipfile -e selected-generator-weights.zip .
python -m zipfile -e experimental-samples.zip .
python -m zipfile -e prerefinement-inputs.zip .
```

Extract each archive directly into the repository root, with no additional enclosing directory. This restores `stylegan2_x0_clean_green/`, `stylegan2_xt_green_t10/`, `stylegan2_xt_green_t25/`, `stylegan2_xt_green_t50/`, `stylegan2_xt_green_t100/`, `stylegan2_xt_green/` (t=300), and `stylegan2_xt_green_t500/`. It also restores `main_experiment/main/`, `main_experiment/pilot/`, `x0_baseline/main/`, `guidance_refinement/main/`, `guidance_refinement/pilot/`, and their runtime selection/manifest files. Final tensors retain the original initial/final values, trajectories, seeds, and timings; PNGs cannot substitute for these tensors.

`assets/checkpoint_manifest.csv` supplies all 28 target/timestep selections, their 25 distinct relative paths, and weight checksums. Original selection CSVs retain their historical absolute paths as execution records; inference resolves weights relative to the scripts. O means original generator weights; E means EMA weights.

| t | c=0 | c=0.1 | c=0.2 | c=0.3 |
|---|---|---|---|---|
| 0 | 20O | 2E | 4E | 3E |
| 10 | 20E | 2E | 3O | 3O |
| 25 | 20E | 3E | 9O | 9O |
| 50 | 18O | 12O | 11O | 3E |
| 100 | 3E | 7O | 14O | 13O |
| 300 | 17E | 18O | 18O | 4O |
| 500 | 17E | 11O | 13O | 19O |

## Evaluate the saved experiments

Keep all five Python scripts together and run from the repository root. After extracting all three archives:

```bash
# Verify the selected intermediate-state checkpoints.
python evaluate_main_experiment.py --phase check

# Experiment 1: recompute metrics/figures from the saved paired tensors.
python evaluate_main_experiment.py --phase experiment1

# Final nine-method Experiment 2: reuse all saved images and refined guidance.
python refine_guidance.py --phase metrics --old main_experiment --x0 x0_baseline --out guidance_refinement
```

The metric commands reuse saved generated samples; they may construct real reference states or download evaluation dependencies. They write into the runtime experiment directories. The submitted results in `results/` remain the original full-precision CSVs and PDFs. Final Experiment 2 comes from `guidance_refinement/results/experiment2/`; the original main-experiment and x0-comparison summaries describe the earlier guidance selection.

For inference from the selected weights, the original generation phases are:

```bash
python evaluate_main_experiment.py --phase gan --batch-size 4
python evaluate_main_experiment.py --phase main --batch-size 4 --selected-scales 5 5 5 20
python evaluate_x0_baseline.py --phase generate
python refine_guidance.py --phase all --old main_experiment --x0 x0_baseline --out guidance_refinement
```

These phases resume existing batches and generate missing ones. The main phase uses the original guidance strengths so the refinement script can verify and preserve its pre-refinement inputs. Use the saved-tensor metric commands above when image regeneration is unnecessary.

`evaluate_stylegan_x300.py` is the historical quick evaluation of **t=300 only**, with fixed original-weight epochs 1–18, four images per target, and no command-line options:

```bash
python evaluate_stylegan_x300.py
```

It skips unavailable epochs. The selected-weight release therefore supports only a partial replay of that historical scan. Final checkpoint selections for all six intermediate timesteps are supplied in the manifest; this script does not reproduce their complete screening. Likewise, `evaluate_x0_baseline.py --phase screen` needs the full training history to repeat the historical x0 screening; final inference uses the supplied selection.

## Training

For new training, use a separate fresh checkout **before extracting selected weights**; inference assets omit discriminator and optimizer state. The original settings train each intermediate model for 20 epochs on forward-diffused CIFAR-10, and the direct GAN for 20 epochs on exactly clean CIFAR-10:

```bash
python train_styleGAN.py --timesteps 300 10 25 50 100 500 --epochs 20
python evaluate_x0_baseline.py --phase train
```

`train_styleGAN.py` also supports `--x300-epochs` and explicit `--allow-weights-only-resume`; full training-state resume requires locally retained training checkpoints. Training records are in `results/training/`. No models were retrained for this submission.

## Guidance refinement

The original pilot tested s ∈ {1, 5, 20, 100, 500}; refinement added {7.5, 10, 15}. Each target/strength pair used four pilot images with seed base 81000. Selection minimized balanced MAE, breaking ties toward the smaller strength. The final strengths are c=0 → 5, c=0.1 → 10, c=0.2 → 7.5, c=0.3 → 10. Only the three changed guided conditions were generated again; all hybrid, direct GAN, standard DDPM, and c=0 guided samples were reused. Held-out evaluation uses 16 images per conditional target, 64 standard DDPM images, and seed base 91000. The saved pilot evidence and changes are in `results/guidance_refinement/`.

## Final results

MAE averages the absolute errors in G−R and G−B. FID and KID below are pooled over 64 images per method; LPIPS and runtime follow the original evaluation. Full precision is retained in `results/experiment2/report_method_summary.csv` and `method_summary.csv`. These small-sample estimates describe the saved experiment.

| Method | MAE | FID | KID | LPIPS | Seconds/image |
|---|---:|---:|---:|---:|---:|
| Direct GAN | 0.0788 | 287.3 | 0.1384 | 0.347 | 0.0085 |
| t10 | 0.0715 | 279.1 | 0.1214 | 0.340 | 0.119 |
| t25 | 0.0743 | 255.9 | 0.0766 | 0.371 | 0.254 |
| t50 | 0.0726 | 254.0 | 0.0519 | 0.381 | 0.481 |
| t100 | 0.0782 | 249.0 | 0.0574 | 0.373 | 0.943 |
| t300 | 0.1011 | 231.7 | 0.0366 | 0.379 | 2.644 |
| t500 | 0.1563 | 210.8 | 0.0098 | 0.455 | 4.562 |
| Guided DDPM | 0.1248 | 224.7 | 0.0160 | 0.455 | 22.654 |
| Standard DDPM | 0.2020 | 203.3 | 0.0090 | 0.460 | 9.382 |

Experiment 1's paired color changes, state-matched SWD, trajectories, and PDF figures are in `results/experiment1/`. Final Experiment 2's metrics, comparisons, runtime figure, and report PDFs are in `results/experiment2/`. Numerical checkpoint screening records are in `results/checkpoint_selection/`.

```text
cs680-final-project/
├── README.md
├── requirements.txt
├── .gitignore
├── train_styleGAN.py
├── evaluate_stylegan_x300.py
├── evaluate_main_experiment.py
├── evaluate_x0_baseline.py
├── refine_guidance.py
├── results/
│   ├── checkpoint_selection/
│   ├── experiment1/
│   ├── experiment2/
│   ├── guidance_refinement/
│   └── training/
└── assets/
    └── checkpoint_manifest.csv
```

The release archives supply the weight and runtime directories alongside this tracked tree. Source cleanup changed whitespace only: all five scripts passed AST equality, non-whitespace token equality (including strings/comments/indentation), and Python syntax compilation. Results, figures, and archive inputs retain their original bytes. The prior commit is preserved on a local backup branch; the submission adds a normal commit without rewriting history.
