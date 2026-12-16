import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchvision import datasets
from torchvision.utils import save_image

from diffusers import DDPMPipeline, DDPMScheduler
from train_styleGAN import Generator

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "main_experiment"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_ID = "google/ddpm-cifar10-32"

TARGETS = [0.0, 0.1, 0.2, 0.3]
TIMESTEPS = [10, 25, 50, 100, 300, 500]

N_IMAGES = 16
N_UNCONDITIONAL = 64
N_PILOT = 4

LATENT_DIM = 100

PILOT_SEED = 81000
TEST_SEED = 91000
REFERENCE_SEED = 101000

GUIDANCE_MULTIPLIERS = [1.0, 5.0, 20.0]

TRACE_TIMESTEPS = {
    999, 900, 800, 700, 600, 500,
    400, 300, 200, 100, 75, 50,
    25, 10, 5, 1, 0
}

METHODS = [
    "x10", "x25", "x50",
    "x100", "x300", "x500",
    "guided", "standard"
]

COLORS = {
    "gr": "#C0392B",
    "gb": "#2874A6"
}

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

# ============================================================
# 2. SELECTED CHECKPOINTS
# ============================================================

SELECTED_CHECKPOINTS = {
    10: {
        0.0: (20, "ema"),
        0.1: (2, "ema"),
        0.2: (3, "original"),
        0.3: (3, "original")
    },
    25: {
        0.0: (20, "ema"),
        0.1: (3, "ema"),
        0.2: (9, "original"),
        0.3: (9, "original")
    },
    50: {
        0.0: (18, "original"),
        0.1: (12, "original"),
        0.2: (11, "original"),
        0.3: (3, "ema")
    },
    100: {
        0.0: (3, "ema"),
        0.1: (7, "original"),
        0.2: (14, "original"),
        0.3: (13, "original")
    },
    300: {
        0.0: (17, "ema"),
        0.1: (18, "original"),
        0.2: (18, "original"),
        0.3: (4, "original")
    },
    500: {
        0.0: (17, "ema"),
        0.1: (11, "original"),
        0.2: (13, "original"),
        0.3: (19, "original")
    }
}

# ============================================================
# 3. GENERAL UTILITIES
# ============================================================


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def cpu_rng(seed):
    return torch.Generator().manual_seed(seed)


def device_rng(seed):
    return torch.Generator(
        device=DEVICE
    ).manual_seed(seed)


def atomic_save(obj, path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load_pt(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )


def write_json(obj, path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    path.write_text(
        json.dumps(obj, indent=2),
        encoding="utf-8"
    )


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def tag(target):
    return f"c{target:.1f}".replace(".", "p")


def scale_tag(scale):
    return f"s{scale:g}".replace(".", "p")


def image_01(x):
    return (x.clamp(-1, 1) + 1) / 2


def image_uint8(x):
    return (
        image_01(x) * 255
    ).round().to(torch.uint8)


def save_figure(fig, path):
    fig.savefig(
        path.with_suffix(".pdf"),
        bbox_inches="tight"
    )
    fig.savefig(
        path.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


def bootstrap_ci(values, seed=123, repeats=5000):
    values = np.asarray(
        values,
        dtype=float
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(values),
        size=(repeats, len(values))
    )
    means = values[indices].mean(axis=1)
    return (
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975))
    )

# ============================================================
# 4. COLOR METRICS
# ============================================================


def margins(x):
    rgb = x.mean(dim=(2, 3))
    return torch.stack([
        rgb[:, 1] - rgb[:, 0],
        rgb[:, 1] - rgb[:, 2]
    ], dim=1)


def balanced_error_per_image(x, target):
    return (
        margins(x) - target
    ).abs().mean(dim=1)


def color_metrics(x, target):
    m = margins(x)
    gr = m[:, 0]
    gb = m[:, 1]
    minimum = m.min(dim=1).values
    error = (m - target).abs()
    balanced = error.mean(dim=1)
    hinge = F.relu(
        target - m
    ).sum(dim=1)
    success = (
        m >= target
    ).all(dim=1).float()
    ci_low, ci_high = bootstrap_ci(
        balanced.cpu().numpy()
    )
    return {
        "gr_mean": gr.mean().item(),
        "gb_mean": gb.mean().item(),
        "gr_std":
            gr.std(unbiased=False).item(),
        "gb_std":
            gb.std(unbiased=False).item(),
        "gr_sem":
            gr.std(unbiased=True).item()
            / math.sqrt(len(x)),
        "gb_sem":
            gb.std(unbiased=True).item()
            / math.sqrt(len(x)),
        "minimum_margin_mean":
            minimum.mean().item(),
        "balanced_mae":
            balanced.mean().item(),
        "balanced_mae_std":
            balanced.std(unbiased=False).item(),
        "balanced_mae_ci_low": ci_low,
        "balanced_mae_ci_high": ci_high,
        "minimum_margin_mae":
            (minimum - target).abs().mean().item(),
        "gr_mae": error[:, 0].mean().item(),
        "gb_mae": error[:, 1].mean().item(),
        "hinge_loss": hinge.mean().item(),
        "success_rate": success.mean().item(),
        "overshoot":
            F.relu(m - target).mean().item(),
        "channel_imbalance":
            (gr - gb).abs().mean().item(),
        "pixel_std": x.std().item(),
        "outside_range":
            (x.abs() > 1).float().mean().item()
    }


def log_chroma(x):
    x = image_01(x)
    eps = 1.0 / 255.0
    gr = torch.log(
        (x[:, 1] + eps) /
        (x[:, 0] + eps)
    )
    gb = torch.log(
        (x[:, 1] + eps) /
        (x[:, 2] + eps)
    )
    return torch.stack([
        gr.mean(dim=(1, 2)),
        gb.mean(dim=(1, 2))
    ], dim=1)

# ============================================================
# 5. CHECKPOINT MANAGEMENT
# ============================================================


def checkpoint_path(timestep, target):
    epoch, weight_type = (
        SELECTED_CHECKPOINTS[timestep][target]
    )
    folder = (
        ROOT / "stylegan2_xt_green"
        if timestep == 300
        else ROOT / f"stylegan2_xt_green_t{timestep}"
    )
    prefix = (
        "generator_ema"
        if weight_type == "ema"
        else "generator"
    )
    path = folder / f"{prefix}_epoch_{epoch}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {path}"
        )
    return path


def check_all_checkpoints():
    rows = []
    for t in TIMESTEPS:
        for c in TARGETS:
            path = checkpoint_path(t, c)
            epoch, kind = (
                SELECTED_CHECKPOINTS[t][c]
            )
            print(
                f"x{t:3d} | c={c:.1f} | "
                f"E{epoch:02d} {kind} | OK"
            )
            rows.append({
                "timestep": t,
                "target": c,
                "epoch": epoch,
                "weight_type": kind,
                "checkpoint": str(path)
            })
    pd.DataFrame(rows).to_csv(
        OUTPUT / "selected_checkpoints.csv",
        index=False
    )
    print("\nAll 24 checkpoint files found.")


def load_generator(timestep, target):
    model = Generator().to(DEVICE)
    model.load_state_dict(
        load_pt(
            checkpoint_path(timestep, target)
        ),
        strict=True
    )
    model.eval()
    model.requires_grad_(False)
    return model

# ============================================================
# 6. PRETRAINED DDPM
# ============================================================


def load_diffusion():
    print("Loading pretrained DDPM...")
    pipe = DDPMPipeline.from_pretrained(
        MODEL_ID
    ).to(DEVICE)
    pipe.unet.eval()
    pipe.unet.requires_grad_(False)
    pipe.scheduler.set_timesteps(1000)
    if pipe.scheduler.config.prediction_type != "epsilon":
        raise ValueError(
            "Expected epsilon-prediction scheduler."
        )
    return pipe

# ============================================================
# 7. REVERSE DIFFUSION
# ============================================================


def reverse_diffusion(
    pipe,
    initial,
    start_t,
    target=None,
    guidance_scale=0.0,
    seed=0
):
    sample = initial.detach().to(DEVICE)
    scheduler = pipe.scheduler
    scheduler.set_timesteps(1000)
    alphas = scheduler.alphas_cumprod.to(
        device=DEVICE,
        dtype=sample.dtype
    )
    rng = device_rng(seed)
    guided = (
        target is not None
        and guidance_scale > 0
    )
    trajectory = []
    forward_passes = 0
    backward_passes = 0
    sync()
    start = time.perf_counter()
    for t in range(start_t, -1, -1):
        timestep = torch.full(
            (len(sample),),
            t,
            dtype=torch.long,
            device=DEVICE
        )
        alpha = alphas[t]
        sqrt_alpha = alpha.sqrt()
        sqrt_noise = (1 - alpha).sqrt()
        if guided:

            # Training-free forward loss guidance.
            # The U-Net weights remain frozen.
            # Only gradients w.r.t. x_t are computed.
            with torch.enable_grad():
                x = (
                    sample.detach()
                    .requires_grad_(True)
                )
                epsilon = pipe.unet(
                    x,
                    timestep
                ).sample
                predicted_clean = (
                    x - sqrt_noise * epsilon
                ) / sqrt_alpha
                m = margins(predicted_clean)

                # Sum across images to avoid changing
                # effective strength with batch size.
                loss = F.relu(
                    target - m
                ).sum()
                gradient = torch.autograd.grad(
                    loss,
                    x,
                    retain_graph=False,
                    create_graph=False
                )[0]
                epsilon_guided = (
                    epsilon
                    + guidance_scale
                    * sqrt_noise
                    * gradient
                ).detach()
                predicted_clean = (
                    predicted_clean.detach()
                )
                epsilon = epsilon.detach()
            del x, gradient, loss, m
            backward_passes += 1
        else:
            with torch.no_grad():
                epsilon = pipe.unet(
                    sample,
                    timestep
                ).sample
                predicted_clean = (
                    sample - sqrt_noise * epsilon
                ) / sqrt_alpha
                epsilon_guided = epsilon
        forward_passes += 1
        if t in TRACE_TIMESTEPS or t == start_t:
            trajectory.append({
                "timestep": t,
                "raw_margins":
                    margins(sample).detach().cpu(),
                "predicted_clean_margins":
                    margins(
                        predicted_clean.clamp(-1, 1)
                    ).detach().cpu()
            })
        with torch.no_grad():
            sample = scheduler.step(
                epsilon_guided,
                t,
                sample.detach(),
                generator=rng
            ).prev_sample.detach()
        if t % 100 == 0:
            if not torch.isfinite(sample).all():
                raise FloatingPointError(
                    f"Invalid sample at t={t}, "
                    f"scale={guidance_scale}"
                )
    if not torch.isfinite(sample).all():
        raise FloatingPointError(
            "Non-finite final image."
        )
    final = sample.clamp(-1, 1)
    trajectory.append({
        "timestep": -1,
        "raw_margins":
            margins(final).cpu(),
        "predicted_clean_margins":
            margins(final).cpu()
    })
    sync()
    elapsed = time.perf_counter() - start
    return {
        "final": final.cpu(),
        "trajectory": trajectory,
        "diffusion_seconds": elapsed,
        "forward_passes": forward_passes,
        "backward_passes": backward_passes
    }

# ============================================================
# 8. OUTPUT PATHS
# ============================================================


def pilot_folder(target, strength):
    return (
        OUTPUT / "pilot" /
        tag(target) /
        scale_tag(strength)
    )


def gan_folder(timestep, target):
    return (
        OUTPUT / "main" /
        f"x{timestep}" /
        tag(target)
    )


def guided_folder(target, strength):
    return (
        OUTPUT / "main" / "guided" /
        tag(target) /
        scale_tag(strength)
    )


def standard_folder():
    return OUTPUT / "main" / "standard"

# ============================================================
# 9. RESUMABLE IMAGE GENERATION
# ============================================================


def read_condition(folder):
    meta = read_json(
        folder / "metadata.json"
    )
    paths = sorted(
        folder.glob("batch_*.pt")
    )
    if not paths:
        raise RuntimeError(
            f"No saved batches: {folder}"
        )
    batches = [
        load_pt(path) for path in paths
    ]
    final = torch.cat([
        b["final"] for b in batches
    ])
    initial = torch.cat([
        b["initial"] for b in batches
    ])
    if len(final) != meta["n_images"]:
        raise RuntimeError(
            f"Incomplete condition: {folder}"
        )
    return {
        "meta": meta,
        "batches": batches,
        "initial": initial,
        "final": final
    }


def generate_condition(
    pipe,
    method,
    target,
    folder,
    n_images,
    batch_size,
    base_seed,
    timestep=None,
    guidance_scale=0.0
):
    folder.mkdir(
        parents=True,
        exist_ok=True
    )
    meta = {
        "method": method,
        "target": target,
        "timestep": timestep,
        "guidance_scale": guidance_scale,
        "n_images": n_images,
        "batch_size": batch_size,
        "base_seed": base_seed
    }
    if method == "gan":
        epoch, weight_type = (
            SELECTED_CHECKPOINTS[timestep][target]
        )
        meta["epoch"] = epoch
        meta["weight_type"] = weight_type
    meta_path = folder / "metadata.json"
    if meta_path.exists():
        if read_json(meta_path) != meta:
            raise RuntimeError(
                f"Configuration mismatch: {folder}. "
                "Use matching settings or a new --out."
            )
    else:
        write_json(meta, meta_path)
    n_batches = math.ceil(
        n_images / batch_size
    )
    generator = None
    print(
        f"\n{method} | "
        f"t={timestep} | "
        f"target={target} | "
        f"scale={guidance_scale:g}",
        flush=True
    )
    for index in range(n_batches):
        path = folder / f"batch_{index:03d}.pt"
        if path.exists():
            print(
                f"  Batch {index + 1}/{n_batches}: "
                "already completed"
            )
            continue
        n = min(
            batch_size,
            n_images - index * batch_size
        )
        seed = base_seed + index
        gan_seconds = 0.0
        if method == "gan":
            if generator is None:
                generator = load_generator(
                    timestep,
                    target
                )
            z = torch.randn(
                n,
                LATENT_DIM,
                generator=cpu_rng(seed)
            ).to(DEVICE)
            c = torch.full(
                (n,),
                target,
                device=DEVICE
            )
            sync()
            start = time.perf_counter()
            with torch.no_grad():
                initial = generator(
                    z,
                    c,
                    noise_mode="const"
                )
            sync()
            gan_seconds = (
                time.perf_counter() - start
            )
            start_t = timestep
        else:
            initial = torch.randn(
                n, 3, 32, 32,
                generator=cpu_rng(seed)
            ).to(DEVICE)
            start_t = 999
        result = reverse_diffusion(
            pipe=pipe,
            initial=initial,
            start_t=start_t,
            target=(
                target
                if method == "guided"
                else None
            ),
            guidance_scale=guidance_scale,
            seed=seed + 1000000
        )
        result["initial"] = initial.detach().cpu()
        result["gan_seconds"] = gan_seconds
        result["total_seconds"] = (
            gan_seconds
            + result["diffusion_seconds"]
        )
        result["seed"] = seed
        atomic_save(result, path)
        save_image(
            image_01(result["final"]),
            folder / f"final_batch_{index:03d}.png",
            nrow=4
        )
        if method == "gan":
            save_image(
                image_01(result["initial"]),
                folder /
                f"initial_batch_{index:03d}.png",
                nrow=4
            )
        message = (
            f"  Batch {index + 1}/{n_batches} | "
            f"{result['total_seconds']:.2f}s"
        )
        if target is not None:
            m = margins(result["final"])
            error = (
                m - target
            ).abs().mean().item()
            message += (
                f" | G-R={m[:, 0].mean():.4f}"
                f" | G-B={m[:, 1].mean():.4f}"
                f" | MAE={error:.4f}"
            )
        print(message, flush=True)
    del generator
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    data = read_condition(folder)
    save_image(
        image_01(data["final"]),
        folder / "all_final_images.png",
        nrow=4
    )
    if method == "gan":
        save_image(
            image_01(data["initial"]),
            folder / "all_initial_images.png",
            nrow=4
        )

# ============================================================
# 10. GUIDANCE CALIBRATION
# ============================================================


def run_pilot(args):
    pipe = load_diffusion()
    rows = []
    for target in TARGETS:
        for strength in args.guidance_scales:
            folder = pilot_folder(
                target,
                strength
            )
            generate_condition(
                pipe=pipe,
                method="guided",
                target=target,
                folder=folder,
                n_images=N_PILOT,
                batch_size=args.batch_size,
                base_seed=PILOT_SEED,
                guidance_scale=strength
            )
            data = read_condition(folder)
            row = {
                "target": target,
                "guidance_scale": strength
            }
            row.update(
                color_metrics(
                    data["final"],
                    target
                )
            )
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(
        OUTPUT / "guidance_pilot_results.csv",
        index=False
    )
    best = (
        df.sort_values([
            "balanced_mae",
            "guidance_scale"
        ])
        .groupby("target", as_index=False)
        .first()
        .sort_values("target")
    )
    selected = {
        str(float(row.target)):
            float(row.guidance_scale)
        for row in best.itertuples()
    }
    write_json(
        selected,
        OUTPUT / "selected_guidance.json"
    )
    print(
        df[[
            "target",
            "guidance_scale",
            "gr_mean",
            "gb_mean",
            "balanced_mae",
            "success_rate"
        ]].to_string(index=False)
    )
    print(
        "\nSelected guidance:",
        json.dumps(selected, indent=2)
    )

# ============================================================
# 11. MAIN GENERATION
# ============================================================


def generate_all_gan(pipe, args):
    check_all_checkpoints()
    for timestep in TIMESTEPS:
        for target in TARGETS:
            generate_condition(
                pipe=pipe,
                method="gan",
                target=target,
                folder=gan_folder(
                    timestep,
                    target
                ),
                n_images=N_IMAGES,
                batch_size=args.batch_size,
                base_seed=TEST_SEED,
                timestep=timestep
            )


def run_gan(args):
    pipe = load_diffusion()
    generate_all_gan(pipe, args)


def run_main(args):
    if args.selected_scales is not None:
        guidance = {
            str(c): float(s)
            for c, s in zip(
                TARGETS,
                args.selected_scales
            )
        }
    else:
        path = OUTPUT / "selected_guidance.json"
        if not path.exists():
            raise FileNotFoundError(
                "Run the guidance pilot first."
            )
        guidance = read_json(path)
    manifest = {
        "selected_guidance": guidance,
        "batch_size": args.batch_size,
        "n_images": N_IMAGES,
        "n_unconditional": N_UNCONDITIONAL
    }
    path = OUTPUT / "main_manifest.json"
    if path.exists():
        if read_json(path) != manifest:
            raise RuntimeError(
                "Main configuration changed. "
                "Use a new output directory."
            )
    else:
        write_json(manifest, path)
    pipe = load_diffusion()

    # 384 GAN-initialized diffusion images.
    generate_all_gan(pipe, args)

    # 64 standard DDPM images.
    generate_condition(
        pipe=pipe,
        method="standard",
        target=None,
        folder=standard_folder(),
        n_images=N_UNCONDITIONAL,
        batch_size=args.batch_size,
        base_seed=TEST_SEED
    )

    # 64 guided DDPM images.
    for c in TARGETS:
        scale = float(guidance[str(c)])
        generate_condition(
            pipe=pipe,
            method="guided",
            target=c,
            folder=guided_folder(
                c,
                scale
            ),
            n_images=N_IMAGES,
            batch_size=args.batch_size,
            base_seed=TEST_SEED,
            guidance_scale=scale
        )
    print("\nMain image generation completed.")

# ============================================================
# 12. REAL CIFAR-10 REFERENCES
# ============================================================


def load_real_images():
    dataset = datasets.CIFAR10(
        root=str(ROOT / "data"),
        train=False,
        download=True
    )
    real = torch.from_numpy(
        dataset.data.copy()
    ).permute(
        0, 3, 1, 2
    ).float() / 127.5 - 1
    permutation = torch.randperm(
        len(real),
        generator=cpu_rng(REFERENCE_SEED)
    )
    reference = real[permutation[:64]]
    baseline = real[
        permutation[64:128]
    ]
    return real, reference, baseline


def real_noisy(clean, noise, scheduler, t):
    alpha = (
        scheduler.alphas_cumprod[t]
        .detach().cpu()
    )
    return (
        alpha.sqrt() * clean
        + (1 - alpha).sqrt() * noise
    )

# ============================================================
# 13. MULTISCALE SWD
# ============================================================


def multiscale_swd(
    real,
    fake,
    centered=False,
    n_projections=128
):
    n = min(len(real), len(fake))
    real = real[:n].float().cpu()
    fake = fake[:n].float().cpu()
    if centered:
        real = real - real.mean(
            dim=(2, 3),
            keepdim=True
        )
        fake = fake - fake.mean(
            dim=(2, 3),
            keepdim=True
        )
    scales = (
        [1, 2, 4, 8, 16]
        if centered
        else [1, 2, 4, 8, 16, 32]
    )
    scores = []
    for scale in scales:
        a = F.avg_pool2d(
            real,
            scale
        ).flatten(1)
        b = F.avg_pool2d(
            fake,
            scale
        ).flatten(1)
        projection = torch.randn(
            a.shape[1],
            n_projections,
            generator=cpu_rng(1234 + scale)
        )
        projection = F.normalize(
            projection,
            dim=0
        )
        pa = (
            a @ projection
        ).sort(dim=0).values
        pb = (
            b @ projection
        ).sort(dim=0).values
        scores.append(
            (pa - pb).abs().mean().item()
        )
    return float(np.mean(scores))

# ============================================================
# 14. FID AND KID
# ============================================================


def load_inception():
    from torchmetrics.image.fid import (
        FrechetInceptionDistance
    )
    metric = FrechetInceptionDistance(
        feature=2048,
        normalize=False
    ).to(DEVICE)
    return metric.inception.eval()


@torch.no_grad()
def inception_features(inception, x):
    features = []
    for batch in x.split(16):
        images = image_uint8(batch).to(DEVICE)
        f = inception(images)
        f = f.reshape(len(batch), -1)
        features.append(
            f.double().cpu()
        )
    return torch.cat(features)


def calculate_fid(real_features, fake_features):

    # Exact low-rank empirical FID calculation.
    a = real_features.double()
    b = fake_features.double()
    mu_a = a.mean(dim=0)
    mu_b = b.mean(dim=0)
    a = (
        a - mu_a
    ) / math.sqrt(len(a) - 1)
    b = (
        b - mu_b
    ) / math.sqrt(len(b) - 1)
    singular = torch.linalg.svdvals(
        a @ b.T
    )
    fid = (
        (mu_a - mu_b).square().sum()
        + a.square().sum()
        + b.square().sum()
        - 2 * singular.sum()
    )
    return max(0.0, fid.item())


def calculate_kid(real_features, fake_features):

    # Unbiased polynomial-kernel MMD estimator.
    a = real_features.double()
    b = fake_features.double()
    d = a.shape[1]
    kaa = (a @ a.T / d + 1).pow(3)
    kbb = (b @ b.T / d + 1).pow(3)
    kab = (a @ b.T / d + 1).pow(3)
    na = len(a)
    nb = len(b)
    term_a = (
        kaa.sum() - kaa.diagonal().sum()
    ) / (na * (na - 1))
    term_b = (
        kbb.sum() - kbb.diagonal().sum()
    ) / (nb * (nb - 1))
    return (
        term_a
        + term_b
        - 2 * kab.mean()
    ).item()

# ============================================================
# 15. HISTOGRAM COMPARISON
# ============================================================


def chroma_histogram(x, bins=32):
    x = image_01(x)
    eps = 1.0 / 255.0
    u = torch.log(
        (x[1] + eps) /
        (x[0] + eps)
    )
    v = torch.log(
        (x[1] + eps) /
        (x[2] + eps)
    )
    i = (
        (u.clamp(-6, 6) + 6)
        / 12 * bins
    ).long().clamp(0, bins - 1)
    j = (
        (v.clamp(-6, 6) + 6)
        / 12 * bins
    ).long().clamp(0, bins - 1)
    indices = (
        i * bins + j
    ).flatten()
    hist = torch.bincount(
        indices,
        minlength=bins * bins
    ).double()
    hist = hist + 1e-3
    return hist / hist.sum()


def matched_histogram_metrics(
    fake,
    real_pool,
    real_pool_margins
):
    distances = torch.cdist(
        margins(fake),
        real_pool_margins
    )
    used = set()
    hellinger = []
    kl = []
    matching_errors = []
    for i in range(len(fake)):
        order = distances[i].argsort()
        index = next(
            int(k)
            for k in order
            if int(k) not in used
        )
        used.add(index)
        p = chroma_histogram(fake[i])
        q = chroma_histogram(real_pool[index])
        h = torch.sqrt(
            0.5 *
            (p.sqrt() - q.sqrt())
            .square().sum()
        )
        divergence = (
            p * (p.log() - q.log())
        ).sum()
        hellinger.append(h.item())
        kl.append(divergence.item())
        matching_errors.append(
            distances[i, index].item()
        )
    return {
        "histogram_hellinger":
            float(np.mean(hellinger)),
        "histogram_kl_fake_to_real":
            float(np.mean(kl)),
        "histogram_matching_error":
            float(np.mean(matching_errors))
    }

# ============================================================
# 16. LPIPS DIVERSITY
# ============================================================


def load_lpips():
    try:
        from torchmetrics.image.lpip import (
            LearnedPerceptualImagePatchSimilarity
        )
        metric = (
            LearnedPerceptualImagePatchSimilarity(
                net_type="alex",
                normalize=False
            )
            .to(DEVICE)
            .eval()
        )
        return metric
    except Exception as exc:
        print(
            f"LPIPS unavailable: {exc}"
        )
        return None


@torch.no_grad()
def pairwise_lpips(metric, x):
    if metric is None:
        return float("nan")
    pairs = list(
        itertools.combinations(
            range(len(x)), 2
        )
    )
    total = 0.0
    count = 0
    for start in range(0, len(pairs), 16):
        group = pairs[start:start + 16]
        i = [p[0] for p in group]
        j = [p[1] for p in group]
        a = F.interpolate(
            x[i].to(DEVICE),
            size=(64, 64),
            mode="bilinear",
            align_corners=False
        )
        b = F.interpolate(
            x[j].to(DEVICE),
            size=(64, 64),
            mode="bilinear",
            align_corners=False
        )
        metric.reset()
        value = metric(a, b).item()
        total += value * len(group)
        count += len(group)
    metric.reset()
    return (
        total / count
        if count > 0
        else float("nan")
    )

# ============================================================
# 17. COLOR TRAJECTORIES
# ============================================================


def trajectory_rows(name, target, data, limit=None):
    rows = []
    offset = 0
    for batch_index, batch in enumerate(
        data["batches"]
    ):
        for item in batch["trajectory"]:
            raw = item["raw_margins"]
            predicted = (
                item["predicted_clean_margins"]
            )
            for i in range(len(raw)):
                index = offset + i
                if limit is not None and index >= limit:
                    continue
                rows.append({
                    "method": name,
                    "target": target,
                    "batch": batch_index,
                    "image_index": index,
                    "timestep":
                        item["timestep"],
                    "raw_gr":
                        raw[i, 0].item(),
                    "raw_gb":
                        raw[i, 1].item(),
                    "predicted_gr":
                        predicted[i, 0].item(),
                    "predicted_gb":
                        predicted[i, 1].item()
                })
        offset += len(batch["final"])
    return rows

# ============================================================
# 18. EXPERIMENT 1
# EFFECT OF DIFFUSION ON COLOR AND REALISM
# ============================================================


def run_experiment1():
    output = (
        OUTPUT / "results" / "experiment1"
    )
    output.mkdir(
        parents=True,
        exist_ok=True
    )
    _, reference, baseline = load_real_images()
    scheduler = DDPMScheduler.from_pretrained(
        MODEL_ID
    )
    noise_a = torch.randn(
        reference.shape,
        generator=cpu_rng(REFERENCE_SEED + 1)
    )
    noise_b = torch.randn(
        baseline.shape,
        generator=cpu_rng(REFERENCE_SEED + 2)
    )
    rows = []
    paired_rows = []
    traces = []
    visual = {}
    for timestep in TIMESTEPS:
        for target in TARGETS:
            data = read_condition(
                gan_folder(timestep, target)
            )
            initial = data["initial"]
            final = data["final"]
            n = len(initial)
            initial_metrics = color_metrics(
                initial,
                target
            )
            final_metrics = color_metrics(
                final,
                target
            )
            before = margins(initial)
            after = margins(final)
            error_before = (
                before - target
            ).abs().mean(dim=1)
            error_after = (
                after - target
            ).abs().mean(dim=1)
            delta = error_after - error_before
            ci_low, ci_high = bootstrap_ci(
                delta.numpy()
            )
            row = {
                "method": f"x{timestep}",
                "timestep": timestep,
                "target": target,
                "n_images": n,
                "epoch":
                    data["meta"]["epoch"],
                "weight_type":
                    data["meta"]["weight_type"],
                "delta_balanced_mae":
                    delta.mean().item(),
                "delta_mae_ci_low": ci_low,
                "delta_mae_ci_high": ci_high,
                "fraction_color_improved":
                    (delta < 0).float().mean().item(),
                "delta_gr":
                    (after[:, 0] - before[:, 0])
                    .mean().item(),
                "delta_gb":
                    (after[:, 1] - before[:, 1])
                    .mean().item(),
                "delta_success_rate":
                    final_metrics["success_rate"]
                    - initial_metrics["success_rate"]
            }
            row.update({
                "initial_" + k: v
                for k, v in
                initial_metrics.items()
            })
            row.update({
                "final_" + k: v
                for k, v in
                final_metrics.items()
            })

            # Correct reference for the initial noisy state.
            real_xt = real_noisy(
                reference[:n],
                noise_a[:n],
                scheduler,
                timestep
            )
            baseline_xt = real_noisy(
                baseline[:n],
                noise_b[:n],
                scheduler,
                timestep
            )

            # Correct reference for the final clean state.
            real_clean = reference[:n]
            baseline_clean = baseline[:n]
            for centered in [False, True]:
                prefix = (
                    "centered_swd"
                    if centered
                    else "raw_swd"
                )
                initial_swd = multiscale_swd(
                    real_xt,
                    initial,
                    centered=centered
                )
                final_swd = multiscale_swd(
                    real_clean,
                    final,
                    centered=centered
                )
                initial_floor = multiscale_swd(
                    real_xt,
                    baseline_xt,
                    centered=centered
                )
                final_floor = multiscale_swd(
                    real_clean,
                    baseline_clean,
                    centered=centered
                )
                row["initial_" + prefix] = (
                    initial_swd
                )
                row["final_" + prefix] = (
                    final_swd
                )
                row["initial_real_real_" + prefix] = (
                    initial_floor
                )
                row["final_real_real_" + prefix] = (
                    final_floor
                )

                # State-matched reference ratios.
                # Descriptive diagnostic, not proof of
                # perceptual improvement.
                ratio_before = (
                    initial_swd
                    / max(initial_floor, 1e-12)
                )
                ratio_after = (
                    final_swd
                    / max(final_floor, 1e-12)
                )
                row["initial_" + prefix + "_ratio"] = (
                    ratio_before
                )
                row["final_" + prefix + "_ratio"] = (
                    ratio_after
                )
                row["delta_" + prefix + "_ratio"] = (
                    ratio_after - ratio_before
                )
            rows.append(row)
            for i in range(n):
                paired_rows.append({
                    "method": f"x{timestep}",
                    "timestep": timestep,
                    "target": target,
                    "image_index": i,
                    "initial_gr":
                        before[i, 0].item(),
                    "initial_gb":
                        before[i, 1].item(),
                    "final_gr":
                        after[i, 0].item(),
                    "final_gb":
                        after[i, 1].item(),
                    "initial_balanced_mae":
                        error_before[i].item(),
                    "final_balanced_mae":
                        error_after[i].item(),
                    "delta_balanced_mae":
                        delta[i].item(),
                    "delta_gr":
                        (after[i, 0] - before[i, 0])
                        .item(),
                    "delta_gb":
                        (after[i, 1] - before[i, 1])
                        .item()
                })
            traces.extend(
                trajectory_rows(
                    f"x{timestep}",
                    target,
                    data
                )
            )
            visual[(timestep, target)] = (
                initial[:4],
                final[:4]
            )
            print(
                f"EXP1 x{timestep} c={target:.1f} | "
                f"Before MAE={error_before.mean():.4f} | "
                f"After MAE={error_after.mean():.4f} | "
                f"Delta={delta.mean():+.4f}"
            )
    df = pd.DataFrame(rows)
    df.to_csv(
        output / "before_after_metrics.csv",
        index=False
    )
    pd.DataFrame(paired_rows).to_csv(
        output / "paired_per_image_metrics.csv",
        index=False
    )
    trajectory_df = pd.DataFrame(traces)
    trajectory_df.to_csv(
        output / "color_trajectories.csv",
        index=False
    )
    summary = (
        df.groupby("timestep", as_index=False)[[
            "initial_balanced_mae",
            "final_balanced_mae",
            "delta_balanced_mae",
            "fraction_color_improved",
            "initial_success_rate",
            "final_success_rate",
            "initial_raw_swd_ratio",
            "final_raw_swd_ratio",
            "initial_centered_swd_ratio",
            "final_centered_swd_ratio"
        ]].mean()
    )
    summary.to_csv(
        output / "experiment1_summary.csv",
        index=False
    )
    plot_experiment1(
        df,
        trajectory_df,
        visual,
        output
    )
    print("\nEXPERIMENT 1 SUMMARY")
    print(
        summary.to_string(index=False)
    )

# ============================================================
# 19. EXPERIMENT 1 FIGURES
# ============================================================


def plot_experiment1(
    df,
    trajectories,
    visual,
    output
):

    # Figure 1: Before/after color response.
    fig, axes = plt.subplots(
        2, 3,
        figsize=(12, 7),
        sharex=True,
        sharey=True
    )
    for ax, timestep in zip(
        axes.flat,
        TIMESTEPS
    ):
        d = df[
            df["timestep"] == timestep
        ].sort_values("target")
        ax.plot(
            TARGETS,
            TARGETS,
            "k--",
            label="Target"
        )
        for channel in ["gr", "gb"]:
            color = COLORS[channel]
            label = (
                "G-R"
                if channel == "gr"
                else "G-B"
            )
            ax.errorbar(
                d["target"],
                d[f"initial_{channel}_mean"],
                yerr=d[f"initial_{channel}_sem"],
                color=color,
                linestyle=":",
                marker="o",
                label=f"Before {label}"
            )
            ax.errorbar(
                d["target"],
                d[f"final_{channel}_mean"],
                yerr=d[f"final_{channel}_sem"],
                color=color,
                linestyle="-",
                marker="s",
                label=f"After {label}"
            )
        ax.set_title(f"x{timestep}")
        ax.set_xticks(TARGETS)
        ax.grid(alpha=0.2)
    handles, labels = (
        axes.flat[0]
        .get_legend_handles_labels()
    )
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5
    )
    fig.supxlabel("Requested green margin")
    fig.supylabel("Achieved green margin")
    fig.tight_layout(
        rect=(0, 0.07, 1, 1)
    )
    save_figure(
        fig,
        output / "fig1_before_after_color"
    )

    # Figure 2: Paired changes in color error.
    fig, ax = plt.subplots(
        figsize=(9, 5)
    )
    x = np.arange(len(TIMESTEPS))
    width = 0.18
    for i, target in enumerate(TARGETS):
        d = df[
            df["target"] == target
        ].set_index("timestep").loc[TIMESTEPS]
        y = d["delta_balanced_mae"].to_numpy()
        low = d["delta_mae_ci_low"].to_numpy()
        high = d["delta_mae_ci_high"].to_numpy()
        error = np.vstack([
            np.maximum(y - low, 0),
            np.maximum(high - y, 0)
        ])
        ax.bar(
            x + (i - 1.5) * width,
            y,
            width=width,
            yerr=error,
            capsize=2,
            label=f"c={target:.1f}"
        )
    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )
    ax.set_xticks(
        x,
        [f"x{t}" for t in TIMESTEPS]
    )
    ax.set_ylabel(
        "Final MAE - initial MAE"
    )
    ax.legend()
    save_figure(
        fig,
        output / "fig2_paired_color_change"
    )

    # Figure 3: State-matched SWD ratios.
    fig, axes = plt.subplots(
        2, 4,
        figsize=(14, 7),
        sharex=True,
        sharey="row"
    )
    for row, metric in enumerate([
        "raw_swd",
        "centered_swd"
    ]):
        for col, target in enumerate(TARGETS):
            ax = axes[row, col]
            d = df[
                df["target"] == target
            ].set_index(
                "timestep"
            ).loc[TIMESTEPS]
            ax.plot(
                TIMESTEPS,
                d[f"initial_{metric}_ratio"],
                marker="o",
                linestyle=":",
                label="Before"
            )
            ax.plot(
                TIMESTEPS,
                d[f"final_{metric}_ratio"],
                marker="s",
                label="After"
            )
            ax.axhline(
                1.0,
                color="black",
                linestyle="--",
                alpha=0.5
            )
            ax.set_xscale("log")
            ax.set_xticks(
                TIMESTEPS,
                labels=[
                    str(t)
                    for t in TIMESTEPS
                ],
                rotation=45
            )
            ax.set_title(
                f"c={target:.1f}"
            )
            if col == 0:
                ax.set_ylabel(
                    metric.replace("_", " ")
                    + " / real-real"
                )
    axes[0, 0].legend()
    fig.supxlabel("Handoff timestep")
    fig.tight_layout()
    save_figure(
        fig,
        output / "fig3_state_matched_swd"
    )

    # Figure 4: Color evolution through denoising.
    for target in TARGETS:
        fig, axes = plt.subplots(
            2, 3,
            figsize=(12, 7),
            sharey=True
        )
        for ax, timestep in zip(
            axes.flat,
            TIMESTEPS
        ):
            d = trajectories[
                (
                    trajectories["method"]
                    == f"x{timestep}"
                )
                &
                (
                    trajectories["target"]
                    == target
                )
            ]
            d = (
                d.groupby("timestep")
                .mean(numeric_only=True)
                .sort_index(ascending=False)
            )
            for channel in ["gr", "gb"]:
                ax.plot(
                    d.index,
                    d[f"raw_{channel}"],
                    color=COLORS[channel],
                    marker="o",
                    markersize=3,
                    label=f"Raw {channel}"
                )
                ax.plot(
                    d.index,
                    d[f"predicted_{channel}"],
                    color=COLORS[channel],
                    linestyle=":",
                    label=f"Estimated clean {channel}"
                )
            ax.axhline(
                target,
                color="black",
                linestyle="--"
            )
            ax.invert_xaxis()
            ax.set_title(f"x{timestep}")
            ax.grid(alpha=0.2)
        axes[0, 0].legend(fontsize=7)
        fig.supxlabel(
            "Reverse timestep (-1 = final image)"
        )
        fig.supylabel("Green margin")
        fig.tight_layout()
        save_figure(
            fig,
            output /
            f"fig4_trajectory_{tag(target)}"
        )

    # Figure 5: Paired before/after image grids.
    for target in TARGETS:
        fig, axes = plt.subplots(
            len(TIMESTEPS),
            8,
            figsize=(10, 8)
        )
        for i, timestep in enumerate(TIMESTEPS):
            initial, final = visual[
                (timestep, target)
            ]
            images = torch.cat([
                initial,
                final
            ])
            for j, ax in enumerate(axes[i]):
                ax.imshow(
                    image_01(images[j])
                    .permute(1, 2, 0)
                    .numpy()
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(
                        f"x{timestep}",
                        rotation=0,
                        labelpad=25
                    )
                if i == 0:
                    ax.set_title(
                        f"{'Before' if j < 4 else 'After'} "
                        f"{j % 4 + 1}",
                        fontsize=8
                    )
        fig.suptitle(
            f"Paired samples: c={target:.1f}"
        )
        fig.tight_layout()
        save_figure(
            fig,
            output /
            f"fig5_paired_images_{tag(target)}"
        )

# ============================================================
# 20. EXPERIMENT 2
# OVERALL MODEL COMPARISON
# ============================================================


def run_experiment2():
    output = (
        OUTPUT / "results" / "experiment2"
    )
    output.mkdir(
        parents=True,
        exist_ok=True
    )
    manifest = read_json(
        OUTPUT / "main_manifest.json"
    )
    guidance = manifest["selected_guidance"]
    real_pool, reference, baseline = (
        load_real_images()
    )
    pool_margins = margins(real_pool)
    inception = load_inception()
    reference_features = inception_features(
        inception,
        reference
    )
    baseline_features = inception_features(
        inception,
        baseline
    )
    lpips = load_lpips()

    # Real-versus-real reference estimates.
    reference_rows = []
    for n in [16, 64]:
        reference_rows.append({
            "n_images": n,
            "real_real_fid":
                calculate_fid(
                    reference_features[:n],
                    baseline_features[:n]
                ),
            "real_real_kid":
                calculate_kid(
                    reference_features[:n],
                    baseline_features[:n]
                ),
            "real_pairwise_lpips":
                pairwise_lpips(
                    lpips,
                    reference[:n]
                )
        })
    pd.DataFrame(reference_rows).to_csv(
        output / "real_reference_metrics.csv",
        index=False
    )
    conditions = []
    for timestep in TIMESTEPS:
        for target in TARGETS:
            conditions.append((
                f"x{timestep}",
                target,
                gan_folder(timestep, target)
            ))
    for target in TARGETS:
        scale = float(guidance[str(target)])
        conditions.append((
            "guided",
            target,
            guided_folder(target, scale)
        ))
    for target in TARGETS:
        conditions.append((
            "standard",
            target,
            standard_folder()
        ))
    rows = []
    sample_rows = []
    traces = []
    features_by_method = {}
    visual = {}
    for name, target, folder in conditions:
        data = read_condition(folder)
        fake = data["final"]

        # Same 16 unconditional reference images
        # evaluated against each requested target.
        # All 64 are used for pooled FID/KID.
        if name == "standard":
            fake = fake[:N_IMAGES]
        n = len(fake)
        cm = color_metrics(
            fake,
            target
        )
        features = inception_features(
            inception,
            fake
        )
        fid = calculate_fid(
            reference_features[:n],
            features
        )
        kid = calculate_kid(
            reference_features[:n],
            features
        )
        chroma = log_chroma(fake)
        batches = data["batches"]
        total_n = sum(
            len(b["final"])
            for b in batches
        )
        row = {
            "method": name,
            "target": target,
            "n_images": n,
            "epoch":
                data["meta"].get("epoch"),
            "weight_type":
                data["meta"].get("weight_type"),
            "guidance_scale":
                data["meta"]["guidance_scale"],
            "fid": fid,
            "kid": kid,
            "log_chroma_gr":
                chroma[:, 0].mean().item(),
            "log_chroma_gb":
                chroma[:, 1].mean().item(),
            "pairwise_lpips":
                pairwise_lpips(lpips, fake),
            "seconds_per_image":
                sum(
                    b["total_seconds"]
                    for b in batches
                ) / total_n,
            "gan_seconds_per_image":
                sum(
                    b["gan_seconds"]
                    for b in batches
                ) / total_n,
            "diffusion_seconds_per_image":
                sum(
                    b["diffusion_seconds"]
                    for b in batches
                ) / total_n,
            "batch_seconds_std":
                float(np.std([
                    b["total_seconds"]
                    for b in batches
                ])),
            "unet_forward_steps":
                batches[0]["forward_passes"],
            "unet_backward_steps":
                batches[0]["backward_passes"]
        }
        row.update({
            "final_" + k: v
            for k, v in cm.items()
        })
        row.update(
            matched_histogram_metrics(
                fake,
                real_pool,
                pool_margins
            )
        )
        rows.append(row)
        features_by_method.setdefault(
            name,
            []
        ).append(features)
        visual[(name, target)] = fake[:4]
        m = margins(fake)
        for i in range(n):
            sample_rows.append({
                "method": name,
                "target": target,
                "image_index": i,
                "gr": m[i, 0].item(),
                "gb": m[i, 1].item(),
                "balanced_mae":
                    (m[i] - target)
                    .abs().mean().item(),
                "minimum_margin":
                    m[i].min().item(),
                "success":
                    int((m[i] >= target).all()),
                "log_chroma_gr":
                    chroma[i, 0].item(),
                "log_chroma_gb":
                    chroma[i, 1].item()
            })
        traces.extend(
            trajectory_rows(
                name,
                target,
                data,
                limit=n
            )
        )
        pd.DataFrame(rows).to_csv(
            output / "condition_metrics.csv",
            index=False
        )
        pd.DataFrame(sample_rows).to_csv(
            output / "per_image_metrics.csv",
            index=False
        )
        print(
            f"EXP2 {name} c={target:.1f} | "
            f"MAE={cm['balanced_mae']:.4f} | "
            f"FID={fid:.2f} | "
            f"KID={kid:.6f} | "
            f"Time={row['seconds_per_image']:.4f}s"
        )
    df = pd.DataFrame(rows)
    pd.DataFrame(traces).to_csv(
        output / "color_trajectories.csv",
        index=False
    )
    summary = []
    for name in METHODS:
        subset = df[
            df["method"] == name
        ]
        if name == "standard":
            data = read_condition(
                standard_folder()
            )
            pooled = inception_features(
                inception,
                data["final"]
            )
        else:
            pooled = torch.cat(
                features_by_method[name]
            )
        row = {
            "method": name,
            "pooled_n": len(pooled),
            "mean_balanced_mae":
                subset[
                    "final_balanced_mae"
                ].mean(),
            "mean_margin_mae":
                subset[
                    "final_minimum_margin_mae"
                ].mean(),
            "mean_hinge_loss":
                subset[
                    "final_hinge_loss"
                ].mean(),
            "mean_success_rate":
                subset[
                    "final_success_rate"
                ].mean(),
            "mean_target_fid":
                subset["fid"].mean(),
            "mean_target_kid":
                subset["kid"].mean(),
            "pooled_fid":
                calculate_fid(
                    reference_features,
                    pooled
                ),
            "pooled_kid":
                calculate_kid(
                    reference_features,
                    pooled
                ),
            "mean_hellinger":
                subset[
                    "histogram_hellinger"
                ].mean(),
            "mean_kl":
                subset[
                    "histogram_kl_fake_to_real"
                ].mean(),
            "mean_lpips":
                subset["pairwise_lpips"].mean(),
            "seconds_per_image":
                subset[
                    "seconds_per_image"
                ].mean(),
            "unet_forward_steps":
                subset[
                    "unet_forward_steps"
                ].iloc[0],
            "unet_backward_steps_min":
                subset[
                    "unet_backward_steps"
                ].min(),
            "unet_backward_steps_max":
                subset[
                    "unet_backward_steps"
                ].max()
        }
        summary.append(row)
    summary_df = pd.DataFrame(summary)
    standard_time = summary_df.loc[
        summary_df["method"] == "standard",
        "seconds_per_image"
    ].iloc[0]
    guided_time = summary_df.loc[
        summary_df["method"] == "guided",
        "seconds_per_image"
    ].iloc[0]
    summary_df["speedup_vs_standard"] = (
        standard_time
        / summary_df["seconds_per_image"]
    )
    summary_df["speedup_vs_guided"] = (
        guided_time
        / summary_df["seconds_per_image"]
    )
    summary_df.to_csv(
        output / "method_summary.csv",
        index=False
    )
    plot_experiment2(
        df,
        summary_df,
        visual,
        output
    )
    print("\nEXPERIMENT 2 SUMMARY")
    print(
        summary_df.to_string(index=False)
    )

# ============================================================
# 21. EXPERIMENT 2 FIGURES
# ============================================================


def plot_experiment2(
    df,
    summary,
    visual,
    output
):

    # Figure 1: Final color response for all methods.
    fig, axes = plt.subplots(
        2, 4,
        figsize=(15, 7),
        sharex=True,
        sharey=True
    )
    for ax, name in zip(
        axes.flat,
        METHODS
    ):
        d = df[
            df["method"] == name
        ].sort_values("target")
        ax.plot(
            TARGETS,
            TARGETS,
            "k--",
            label="Target"
        )
        for channel in ["gr", "gb"]:
            ax.errorbar(
                d["target"],
                d[f"final_{channel}_mean"],
                yerr=d[f"final_{channel}_sem"],
                color=COLORS[channel],
                marker="o",
                label=(
                    "G-R"
                    if channel == "gr"
                    else "G-B"
                )
            )
        ax.set_title(name)
        ax.set_xticks(TARGETS)
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.supxlabel("Requested green margin")
    fig.supylabel("Achieved green margin")
    fig.tight_layout()
    save_figure(
        fig,
        output / "fig1_final_color_response"
    )

    # Figure 2: Color accuracy by target.
    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4)
    )
    for name in METHODS:
        d = df[
            df["method"] == name
        ].sort_values("target")
        axes[0].plot(
            d["target"],
            d["final_balanced_mae"],
            marker="o",
            label=name
        )
        axes[1].plot(
            d["target"],
            d["final_success_rate"],
            marker="o",
            label=name
        )
    axes[0].set_ylabel("Balanced MAE")
    axes[1].set_ylabel("Constraint success rate")
    for ax in axes:
        ax.set_xlabel("Requested margin")
        ax.set_xticks(TARGETS)
        ax.grid(alpha=0.2)
    axes[1].legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8
    )
    fig.tight_layout()
    save_figure(
        fig,
        output / "fig2_color_accuracy"
    )

    # Figure 3: Overall quality/accuracy/runtime trade-off.
    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 4.5)
    )
    for ax, metric, ylabel in [
        (axes[0], "pooled_fid", "FID (N=64)"),
        (axes[1], "pooled_kid", "KID (N=64)"),
        (
            axes[2],
            "seconds_per_image",
            "Seconds per image"
        )
    ]:
        for row in summary.itertuples():
            x = row.mean_balanced_mae
            y = getattr(row, metric)
            marker = (
                "s"
                if row.method == "guided"
                else "^"
                if row.method == "standard"
                else "o"
            )
            ax.scatter(
                x, y,
                marker=marker,
                s=45
            )
            ax.annotate(
                row.method,
                (x, y),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8
            )
        ax.set_xlabel("Mean final balanced MAE")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(
        fig,
        output / "fig3_quality_efficiency"
    )

    # Figure 4: Per-target FID versus color error.
    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 8)
    )
    for ax, target in zip(
        axes.flat,
        TARGETS
    ):
        d = df[
            df["target"] == target
        ]
        for row in d.itertuples():
            ax.scatter(
                row.final_balanced_mae,
                row.fid
            )
            ax.annotate(
                row.method,
                (
                    row.final_balanced_mae,
                    row.fid
                ),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=8
            )
        ax.set_title(f"c={target:.1f}")
        ax.set_xlabel("Final balanced MAE")
        ax.set_ylabel("FID (N=16)")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(
        fig,
        output / "fig4_per_target_tradeoff"
    )

    # Figure 5: Visual comparison.
    for target in TARGETS:
        fig, axes = plt.subplots(
            len(METHODS),
            4,
            figsize=(5, 10)
        )
        for i, name in enumerate(METHODS):
            images = visual[
                (name, target)
            ]
            for j, ax in enumerate(axes[i]):
                ax.imshow(
                    image_01(images[j])
                    .permute(1, 2, 0)
                    .numpy()
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(
                        name,
                        rotation=0,
                        labelpad=30
                    )
        fig.suptitle(
            f"Final images: c={target:.1f}"
        )
        fig.tight_layout()
        save_figure(
            fig,
            output /
            f"fig5_visual_comparison_{tag(target)}"
        )

    # Figure 6: Inference runtime.
    fig, ax = plt.subplots(
        figsize=(9, 4.5)
    )
    d = summary.set_index(
        "method"
    ).loc[METHODS]
    ax.bar(
        METHODS,
        d["seconds_per_image"]
    )
    ax.set_ylabel("Seconds per image")
    ax.tick_params(
        axis="x",
        rotation=30
    )
    fig.tight_layout()
    save_figure(
        fig,
        output / "fig6_inference_runtime"
    )

# ============================================================
# 22. COMMAND LINE INTERFACE
# ============================================================


def main():
    global OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=[
            "check",
            "pilot",
            "gan",
            "main",
            "experiment1",
            "experiment2",
            "metrics"
        ],
        required=True
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )
    parser.add_argument(
        "--guidance-scales",
        type=float,
        nargs="+",
        default=GUIDANCE_MULTIPLIERS
    )
    parser.add_argument(
        "--selected-scales",
        type=float,
        nargs=4,
        default=None
    )
    parser.add_argument(
        "--out",
        type=str,
        default="main_experiment"
    )
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 4:
        raise ValueError(
            "Batch size must be between 1 and 4."
        )
    if any(
        s < 0 or not math.isfinite(s)
        for s in args.guidance_scales
    ):
        raise ValueError(
            "Guidance scales must be finite "
            "and nonnegative."
        )
    if args.selected_scales is not None:
        if any(
            s < 0 or not math.isfinite(s)
            for s in args.selected_scales
        ):
            raise ValueError(
                "Invalid selected guidance scale."
            )
    OUTPUT = ROOT / args.out
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )
    print("=" * 60)
    print("COLOR-CONTROL MAIN EXPERIMENT")
    print("Device:", DEVICE)
    print("Phase:", args.phase)
    print("Output:", OUTPUT)
    if DEVICE == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )
    print("=" * 60)
    if args.phase == "check":
        check_all_checkpoints()
    elif args.phase == "pilot":
        run_pilot(args)
    elif args.phase == "gan":
        run_gan(args)
    elif args.phase == "main":
        run_main(args)
    elif args.phase == "experiment1":
        run_experiment1()
    elif args.phase == "experiment2":
        run_experiment2()
    elif args.phase == "metrics":
        run_experiment1()
        run_experiment2()
    print("\nCompleted:", args.phase)

if __name__ == "__main__":
    main()
