import csv
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torchvision.utils import save_image

from diffusers import DDPMPipeline
from torchmetrics.image.fid import FrechetInceptionDistance

from train_styleGAN import Generator

# ============================================================
# SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT_DIR = ROOT / "stylegan2_xt_green"

SWD_FILE = (
    ROOT
    / "stylegan_x300_evaluation"
    / "original"
    / "green_control_results.csv"
)

OUTPUT_DIR = ROOT / "stylegan_quick_fid_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = list(range(1, 19))

TARGET_MARGINS = [0.0, 0.1, 0.2, 0.3]

# Four images per target margin
N_IMAGES = 4

LATENT_DIM = 100
T_HANDOFF = 300

SEED = 123

USE_EMA = False

PREFIX = "generator_ema" if USE_EMA else "generator"

# ============================================================
# CSV UTILITY
# ============================================================


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

# ============================================================
# LOAD PREVIOUS SWD RESULTS
# ============================================================


def load_swd():
    results = {}
    if not SWD_FILE.exists():
        print("Previous SWD results not found.")
        return results
    with open(SWD_FILE, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (
                int(row["epoch"]),
                round(float(row["target"]), 2)
            )
            results[key] = {
                "raw_swd": float(row["raw_swd"]),
                "centered_swd": float(row["centered_swd"])
            }
    print(f"Loaded {len(results)} SWD results.")
    return results

# ============================================================
# GREEN CONTROL STATISTICS
# ============================================================


def color_stats(x, target):
    rgb = x.mean(dim=(2, 3))
    r, g, b = rgb.unbind(dim=1)
    gr = g - r
    gb = g - b
    margin = torch.minimum(gr, gb)
    return {
        "gr": gr.mean().item(),
        "gb": gb.mean().item(),
        "margin": margin.mean().item(),
        "mae": (margin - target).abs().mean().item(),
        "success": (
            margin >= target
        ).float().mean().item() * 100
    }

# ============================================================
# GENERATE STYLEGAN x300
# ============================================================


@torch.inference_mode()
def generate(G, fixed_z, margin):
    target = torch.full(
        (len(fixed_z),),
        margin,
        dtype=torch.float32,
        device=DEVICE
    )
    x300 = G(
        fixed_z.to(DEVICE),
        target,
        noise_mode="const"
    )
    if not torch.isfinite(x300).all():
        raise RuntimeError(
            "Generator produced NaN or Inf."
        )

    # Do not clip raw intermediate states.
    return x300.float()

# ============================================================
# REVERSE DIFFUSION: x300 -> x0
# ============================================================


@torch.inference_mode()
def denoise(x300, unet, scheduler):

    # Use the same reverse diffusion noise for every
    # checkpoint and every target margin.
    rng = torch.Generator(
        device=DEVICE
    ).manual_seed(SEED + 300)
    scheduler.set_timesteps(1000)
    sample = x300.to(DEVICE)
    for t in range(T_HANDOFF, -1, -1):
        timestep = torch.full(
            (len(sample),),
            t,
            dtype=torch.long,
            device=DEVICE
        )
        noise_pred = unet(
            sample,
            timestep
        ).sample
        sample = scheduler.step(
            noise_pred,
            t,
            sample,
            generator=rng
        ).prev_sample
    if not torch.isfinite(sample).all():
        raise RuntimeError(
            "Diffusion produced NaN or Inf."
        )
    return sample.float().cpu().clamp(-1, 1)

# ============================================================
# EXTRACT INCEPTION FEATURES
# ============================================================


@torch.inference_mode()
def extract_features(inception, images):

    # Convert [-1,1] to uint8 [0,255].
    images = (
        (images.clamp(-1, 1) + 1) * 127.5
    ).round().to(torch.uint8)
    features = []
    for batch in images.split(4):
        f = inception(
            batch.to(DEVICE)
        )
        features.append(
            f.reshape(len(batch), -1)
            .double()
            .cpu()
        )
    return torch.cat(features)

# ============================================================
# FAST FID FOR SMALL SAMPLE SETS
# ============================================================


def calculate_fid(real_features, fake_features):
    """
    Standard empirical FID using a low-rank
    covariance formulation.

    This avoids constructing and decomposing
    2048 x 2048 covariance matrices.

    Especially useful for 4 or 16 images.
    """
    real_features = real_features.double()
    fake_features = fake_features.double()
    nr = len(real_features)
    nf = len(fake_features)
    if nr < 2 or nf < 2:
        raise ValueError(
            "FID requires at least two samples."
        )
    mu_real = real_features.mean(dim=0)
    mu_fake = fake_features.mean(dim=0)
    a = (
        real_features - mu_real
    ) / np.sqrt(nr - 1)
    b = (
        fake_features - mu_fake
    ) / np.sqrt(nf - 1)
    mean_distance = (
        (mu_real - mu_fake) ** 2
    ).sum()
    trace_real = (a ** 2).sum()
    trace_fake = (b ** 2).sum()
    singular_values = torch.linalg.svdvals(
        a @ b.T
    )
    covariance_term = (
        2 * singular_values.sum()
    )
    fid = (
        mean_distance
        + trace_real
        + trace_fake
        - covariance_term
    )
    return max(0.0, fid.item())

# ============================================================
# SAVE IMAGE GRID
# ============================================================


def save_grid(images, filename):
    images = images.detach().cpu()
    visual = (
        images.clamp(-1, 1) + 1
    ) / 2
    save_image(
        visual,
        OUTPUT_DIR / filename,
        nrow=4,
        padding=2
    )

# ============================================================
# INDIVIDUAL EPOCH PLOTS
# ============================================================


def plot_epoch(epoch, rows, baseline_fid):
    targets = [
        r["target"] for r in rows
    ]
    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 4.5)
    )

    # --------------------------------------------------------
    # Before diffusion
    # --------------------------------------------------------
    axes[0].plot(
        targets,
        [r["gr_x300"] for r in rows],
        "ro-",
        label="G - R"
    )
    axes[0].plot(
        targets,
        [r["gb_x300"] for r in rows],
        "bs-",
        label="G - B"
    )
    axes[0].plot(
        targets,
        targets,
        "k--",
        label="Target"
    )
    axes[0].set_title("Before diffusion: x300")
    axes[0].set_ylabel("Channel difference")

    # --------------------------------------------------------
    # After diffusion
    # --------------------------------------------------------
    axes[1].plot(
        targets,
        [r["gr_x0"] for r in rows],
        "ro-",
        label="G - R"
    )
    axes[1].plot(
        targets,
        [r["gb_x0"] for r in rows],
        "bs-",
        label="G - B"
    )
    axes[1].plot(
        targets,
        targets,
        "k--",
        label="Target"
    )
    axes[1].set_title("After diffusion: x0")
    axes[1].set_ylabel("Channel difference")

    # --------------------------------------------------------
    # Final FID
    # --------------------------------------------------------
    axes[2].plot(
        targets,
        [r["fid_x0"] for r in rows],
        color="purple",
        marker="o",
        label="Final FID"
    )
    axes[2].axhline(
        baseline_fid,
        color="black",
        linestyle="--",
        label="Real vs real"
    )
    axes[2].set_title("Final image FID (4 samples)")
    axes[2].set_ylabel("FID")
    for ax in axes:
        ax.set_xlabel("Target green margin")
        ax.set_xticks(targets)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle(f"StyleGAN Epoch {epoch}")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / f"epoch_{epoch:02d}_evaluation.png",
        dpi=200
    )
    plt.close(fig)

# ============================================================
# MAIN
# ============================================================


def main():
    print("=" * 65)
    print("QUICK STYLEGAN + DDPM EVALUATION")
    print("=" * 65)
    print("Device:", DEVICE)
    print("Images per target:", N_IMAGES)
    print(
        "Images per epoch:",
        N_IMAGES * len(TARGET_MARGINS)
    )
    print(
        "Total generated images:",
        N_IMAGES * len(TARGET_MARGINS) * len(EPOCHS)
    )
    print("FID reference: CLEAN CIFAR-10")
    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    previous_swd = load_swd()

    # ========================================================
    # FIXED LATENT VECTORS
    # ========================================================
    rng = torch.Generator().manual_seed(SEED)

    # Use the first four vectors from the previous
    # 64-image color-control experiment.
    fixed_z = torch.randn(
        64,
        LATENT_DIM,
        generator=rng
    )[:N_IMAGES]

    # ========================================================
    # LOAD CLEAN CIFAR-10 REFERENCE IMAGES
    # ========================================================
    dataset = datasets.CIFAR10(
        root=str(ROOT / "data"),
        train=False,
        download=True,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5, 0.5, 0.5),
                (0.5, 0.5, 0.5)
            )
        ])
    )
    rng_real = torch.Generator().manual_seed(
        SEED + 100
    )
    indices = torch.randperm(
        len(dataset),
        generator=rng_real
    )
    n_total = N_IMAGES * len(TARGET_MARGINS)
    reference = torch.stack([
        dataset[i.item()][0]
        for i in indices[512:512 + n_total]
    ])
    baseline_real = torch.stack([
        dataset[i.item()][0]
        for i in indices[1024:1024 + n_total]
    ])
    save_grid(
        reference,
        "real_clean_cifar10.png"
    )

    # ========================================================
    # LOAD INCEPTION MODEL
    # ========================================================
    print("\nLoading Inception-v3...")
    fid_metric = FrechetInceptionDistance(
        feature=2048,
        normalize=False
    )
    inception = fid_metric.inception.to(DEVICE).eval()
    inception.requires_grad_(False)
    real_features = extract_features(
        inception,
        reference
    )
    baseline_features = extract_features(
        inception,
        baseline_real
    )

    # Four-image baseline for each target.
    baseline_fid_4 = calculate_fid(
        real_features[:N_IMAGES],
        baseline_features[:N_IMAGES]
    )

    # Sixteen-image baseline for the whole epoch.
    baseline_fid_16 = calculate_fid(
        real_features,
        baseline_features
    )
    print("\nReal vs real FID:")
    print(f"  4 images:  {baseline_fid_4:.4f}")
    print(f"  16 images: {baseline_fid_16:.4f}")
    write_csv(
        OUTPUT_DIR / "fid_baseline.csv",
        [
            {
                "n_images": N_IMAGES,
                "fid": baseline_fid_4
            },
            {
                "n_images": n_total,
                "fid": baseline_fid_16
            }
        ]
    )

    # ========================================================
    # LOAD PRETRAINED DDPM
    # ========================================================
    print("\nLoading pretrained DDPM...")
    pipe = DDPMPipeline.from_pretrained(
        "google/ddpm-cifar10-32"
    ).to(DEVICE)
    unet = pipe.unet.eval()
    unet.requires_grad_(False)
    scheduler = pipe.scheduler

    # ========================================================
    # INITIALIZE STYLEGAN
    # ========================================================
    G = Generator(
        latent_dim=LATENT_DIM
    ).to(DEVICE)
    G.eval()
    G.requires_grad_(False)
    results = []
    summaries = []

    # ========================================================
    # EVALUATE ALL 18 EPOCHS
    # ========================================================
    for epoch in EPOCHS:
        checkpoint_path = (
            CHECKPOINT_DIR
            / f"{PREFIX}_epoch_{epoch}.pt"
        )
        if not checkpoint_path.exists():
            print(f"Missing checkpoint: Epoch {epoch}")
            continue
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )
        G.load_state_dict(
            checkpoint,
            strict=True
        )
        del checkpoint
        G.eval()
        print("\n" + "=" * 65)
        print(f"EVALUATING EPOCH {epoch}")
        print("=" * 65)
        epoch_rows = []
        all_x300 = []
        all_x0 = []
        all_features = []

        # ====================================================
        # FOUR IMAGES PER TARGET MARGIN
        # ====================================================
        for margin in TARGET_MARGINS:
            print(
                f"\nTarget margin: {margin:.2f}",
                flush=True
            )
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()

            # ------------------------------------------------
            # Generate four noisy images
            # ------------------------------------------------
            x300 = generate(
                G,
                fixed_z,
                margin
            )
            before = color_stats(
                x300,
                margin
            )

            # ------------------------------------------------
            # Denoise the four images
            # ------------------------------------------------
            x0 = denoise(
                x300,
                unet,
                scheduler
            )
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            # ------------------------------------------------
            # Final green control
            # ------------------------------------------------
            after = color_stats(
                x0,
                margin
            )

            # ------------------------------------------------
            # Final image FID
            # ------------------------------------------------
            fake_features = extract_features(
                inception,
                x0
            )
            fid = calculate_fid(
                real_features[:N_IMAGES],
                fake_features
            )

            # ------------------------------------------------
            # Previous SWD
            # ------------------------------------------------
            swd = previous_swd.get(
                (
                    epoch,
                    round(margin, 2)
                ),
                {}
            )

            # ------------------------------------------------
            # Record results
            # ------------------------------------------------
            row = {
                "epoch": epoch,
                "target": margin,
                "n_images": N_IMAGES,
                "gr_x300": before["gr"],
                "gb_x300": before["gb"],
                "margin_x300": before["margin"],
                "success_x300": before["success"],
                "mae_x300": before["mae"],
                "gr_x0": after["gr"],
                "gb_x0": after["gb"],
                "margin_x0": after["margin"],
                "success_x0": after["success"],
                "mae_x0": after["mae"],
                "fid_x0": fid,
                "fid_real_baseline": baseline_fid_4,
                "raw_swd": swd.get(
                    "raw_swd",
                    float("nan")
                ),
                "centered_swd": swd.get(
                    "centered_swd",
                    float("nan")
                ),
                "generation_time_seconds": elapsed
            }
            results.append(row)
            epoch_rows.append(row)
            all_x300.append(x300.cpu())
            all_x0.append(x0)
            all_features.append(fake_features)

            # ------------------------------------------------
            # Save four-image grids for each target
            # ------------------------------------------------
            save_grid(
                x300,
                f"epoch_{epoch:02d}"
                f"_margin_{margin:.1f}_x300.png"
            )
            save_grid(
                x0,
                f"epoch_{epoch:02d}"
                f"_margin_{margin:.1f}_x0.png"
            )

            # ------------------------------------------------
            # Print results
            # ------------------------------------------------
            print("Before diffusion:")
            print(f"  G-R: {before['gr']:.6f}")
            print(f"  G-B: {before['gb']:.6f}")
            print(f"  Margin: {before['margin']:.6f}")
            print("After diffusion:")
            print(f"  G-R: {after['gr']:.6f}")
            print(f"  G-B: {after['gb']:.6f}")
            print(f"  Margin: {after['margin']:.6f}")
            print(f"  MAE: {after['mae']:.6f}")
            print("Image quality:")
            print(f"  Final FID: {fid:.4f}")
            print(
                f"  Raw SWD: {row['raw_swd']:.6f}"
            )
            print(
                f"  Centered SWD: "
                f"{row['centered_swd']:.6f}"
            )
            print(
                f"  Time: {elapsed:.2f} seconds"
            )

            # Save after every completed target.
            write_csv(
                OUTPUT_DIR / "target_results.csv",
                results
            )

        # ====================================================
        # COMBINED 16-IMAGE GRIDS
        # ====================================================
        save_grid(
            torch.cat(all_x300),
            f"epoch_{epoch:02d}_all_x300.png"
        )
        save_grid(
            torch.cat(all_x0),
            f"epoch_{epoch:02d}_all_x0.png"
        )

        # ====================================================
        # COMBINED FID FOR ALL 16 IMAGES
        # ====================================================
        pooled_features = torch.cat(
            all_features
        )
        pooled_fid = calculate_fid(
            real_features,
            pooled_features
        )
        mean_fid = float(np.mean([
            r["fid_x0"] for r in epoch_rows
        ]))
        summary = {
            "epoch": epoch,
            "n_images": n_total,
            "pooled_fid_16": pooled_fid,
            "mean_fid_4": mean_fid,
            "fid_baseline_16": baseline_fid_16,
            "mean_raw_swd": float(np.mean([
                r["raw_swd"] for r in epoch_rows
            ])),
            "mean_centered_swd": float(np.mean([
                r["centered_swd"] for r in epoch_rows
            ])),
            "mean_mae_x300": float(np.mean([
                r["mae_x300"] for r in epoch_rows
            ])),
            "mean_mae_x0": float(np.mean([
                r["mae_x0"] for r in epoch_rows
            ])),
            "green_range_x300": (
                epoch_rows[-1]["margin_x300"]
                - epoch_rows[0]["margin_x300"]
            ),
            "green_range_x0": (
                epoch_rows[-1]["margin_x0"]
                - epoch_rows[0]["margin_x0"]
            ),
            "total_time_seconds": sum([
                r["generation_time_seconds"]
                for r in epoch_rows
            ])
        }
        summaries.append(summary)
        write_csv(
            OUTPUT_DIR / "epoch_summary.csv",
            summaries
        )
        plot_epoch(
            epoch,
            epoch_rows,
            baseline_fid_4
        )
        print("\n" + "-" * 50)
        print(f"EPOCH {epoch} SUMMARY")
        print("-" * 50)
        print(f"Pooled FID (16 images): {pooled_fid:.4f}")
        print(f"Mean FID (4 per target): {mean_fid:.4f}")
        print(f"Real baseline: {baseline_fid_16:.4f}")
        print(
            f"Green range before: "
            f"{summary['green_range_x300']:.4f}"
        )
        print(
            f"Green range after: "
            f"{summary['green_range_x0']:.4f}"
        )
        print(
            f"Total generation time: "
            f"{summary['total_time_seconds']:.2f}s"
        )
    if not summaries:
        raise RuntimeError(
            "No checkpoints evaluated."
        )

    # ========================================================
    # FINAL FID RANKING
    # ========================================================
    ranked = sorted(
        summaries,
        key=lambda r: r["pooled_fid_16"]
    )
    write_csv(
        OUTPUT_DIR / "fid_ranking.csv",
        ranked
    )

    # ========================================================
    # FID ACROSS ALL EPOCHS
    # ========================================================
    fig, ax = plt.subplots(
        figsize=(12, 5)
    )
    ax.plot(
        [r["epoch"] for r in summaries],
        [r["pooled_fid_16"] for r in summaries],
        marker="o",
        label="Generated vs real"
    )
    ax.axhline(
        baseline_fid_16,
        color="black",
        linestyle="--",
        label="Real vs real"
    )
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Final FID")
    ax.set_title(
        "StyleGAN + DDPM: FID across epochs"
    )
    ax.set_xticks([
        r["epoch"] for r in summaries
    ])
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "fid_all_epochs.png",
        dpi=300
    )
    plt.close(fig)

    # ========================================================
    # FID AT EACH TARGET ACROSS ALL EPOCHS
    # ========================================================
    fig, ax = plt.subplots(
        figsize=(12, 5)
    )
    for margin in TARGET_MARGINS:
        rows = [
            r for r in results
            if r["target"] == margin
        ]
        ax.plot(
            [r["epoch"] for r in rows],
            [r["fid_x0"] for r in rows],
            marker="o",
            label=f"Target {margin:.1f}"
        )
    ax.axhline(
        baseline_fid_4,
        color="black",
        linestyle="--",
        label="Real vs real"
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Final FID (4 images)")
    ax.set_title("FID across green margins")
    ax.set_xticks([
        r["epoch"] for r in summaries
    ])
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "fid_by_target.png",
        dpi=300
    )
    plt.close(fig)

    # ========================================================
    # FID VS SWD
    # ========================================================
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )
    for ax, metric in [
        (axes[0], "mean_raw_swd"),
        (axes[1], "mean_centered_swd")
    ]:
        valid = [
            r for r in summaries
            if np.isfinite(r[metric])
        ]
        for row in valid:
            ax.scatter(
                row[metric],
                row["pooled_fid_16"],
                s=50
            )
            ax.annotate(
                str(row["epoch"]),
                (
                    row[metric],
                    row["pooled_fid_16"]
                ),
                xytext=(5, 5),
                textcoords="offset points"
            )
        ax.set_xlabel(metric)
        ax.set_ylabel("Final pooled FID")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "fid_vs_swd.png",
        dpi=300
    )
    plt.close(fig)

    # ========================================================
    # PRINT FINAL RESULTS
    # ========================================================
    print("\n" + "=" * 90)
    print("FINAL EPOCH RANKING BY POOLED FID")
    print("=" * 90)
    for rank, row in enumerate(ranked, 1):
        print(
            f"{rank:2d}. "
            f"Epoch {row['epoch']:2d} | "
            f"FID: {row['pooled_fid_16']:.4f} | "
            f"SWD: {row['mean_centered_swd']:.4f} | "
            f"MAE: {row['mean_mae_x0']:.4f} | "
            f"Green range: "
            f"{row['green_range_x0']:.4f}"
        )
    print("\nEvaluation complete.")
    print("Results saved to:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
