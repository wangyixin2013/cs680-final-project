import argparse
import hashlib
import time
from pathlib import Path

import pandas as pd
import torch
from torchvision import datasets, transforms

import train_styleGAN as T
import evaluate_main_experiment as E

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

WEIGHTS = ROOT / "stylegan2_x0_clean_green"

OUT = ROOT / "x0_baseline"

OLD = ROOT / "main_experiment"

SELECTION = OUT / "selected_x0.json"

EPOCHS = 20

TARGETS = [0.0, 0.1, 0.2, 0.3]

SCREEN_N = 64
SCREEN_SEED = 123
SCREEN_BATCH = 16

TEST_BATCH = 4

DEVICE = T.DEVICE

# ============================================================
# CLEAN IMAGE TRAINING
# ============================================================


class CleanScheduler:
    def add_noise(self, clean, noise, timesteps):
        if not torch.all(timesteps == 0):
            raise ValueError(
                "CleanScheduler is for x0 only"
            )

        # Return exactly clean CIFAR-10 images.
        # No Gaussian noise is added.
        return clean


def train():
    if DEVICE != "cuda":
        raise RuntimeError(
            "CUDA unavailable; check Python environment."
        )
    torch.backends.cudnn.benchmark = True
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5,) * 3,
            (0.5,) * 3
        )
    ])
    dataset = datasets.CIFAR10(
        root=str(ROOT / "data"),
        train=True,
        download=True,
        transform=transform
    )
    old_dir = T.get_output_dir
    old_config = T.get_config

    def clean_config(t):
        config = old_config(t)
        config["training_data"] = (
            "exact_clean_cifar10"
        )
        return config

    # Temporarily override the output directory
    # and configuration for this training run only.
    T.get_output_dir = lambda t: WEIGHTS
    T.get_config = clean_config
    try:
        T.train_one_timestep(
            timestep=0,
            target_epochs=EPOCHS,
            dataset=dataset,
            scheduler=CleanScheduler(),
            allow_weights_only=False
        )
    finally:
        T.get_output_dir = old_dir
        T.get_config = old_config

# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================


def checkpoint(epoch, kind):
    prefix = (
        "generator_ema"
        if kind == "ema"
        else "generator"
    )
    return (
        WEIGHTS / f"{prefix}_epoch_{epoch}.pt"
    )


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_generator(epoch, kind):
    model = T.Generator().to(DEVICE)
    model.load_state_dict(
        E.load_pt(
            checkpoint(epoch, kind)
        ),
        strict=True
    )
    return model.eval().requires_grad_(False)

# ============================================================
# SCREEN ALL 40 CHECKPOINTS
# ============================================================


@torch.no_grad()
def screen():
    z = torch.randn(
        SCREEN_N,
        T.LATENT_DIM,
        generator=E.cpu_rng(SCREEN_SEED)
    )
    rows = []
    for epoch in range(1, EPOCHS + 1):
        for kind in ("original", "ema"):
            model = load_generator(
                epoch,
                kind
            )
            for c in TARGETS:
                batches = []
                for zb in z.split(SCREEN_BATCH):
                    target = torch.full(
                        (len(zb),),
                        c,
                        device=DEVICE
                    )
                    images = model(
                        zb.to(DEVICE),
                        target,
                        noise_mode="const"
                    ).cpu()
                    batches.append(images)
                raw = torch.cat(batches)
                if not torch.isfinite(raw).all():
                    raise FloatingPointError(
                        f"Invalid output: "
                        f"epoch={epoch}, {kind}"
                    )
                row = {
                    "timestep": 0,
                    "epoch": epoch,
                    "weight_type": kind,
                    "target": c,
                    "n_images": len(raw)
                }
                row.update(
                    E.color_metrics(raw, c)
                )

                # Keep every clipped color metric alongside the raw metrics.
                # Checkpoint selection below still uses raw balanced_mae only.
                row.update({
                    "clipped_" + key: value
                    for key, value in E.color_metrics(
                        raw.clamp(-1, 1), c
                    ).items()
                })
                rows.append(row)
            del model
            print(
                f"Screened epoch {epoch:02d}, "
                f"{kind}",
                flush=True
            )
    df = pd.DataFrame(rows)
    df.to_csv(
        OUT / "all_x0_target_results.csv",
        index=False
    )

    # Select the best checkpoint independently
    # for every target, using the same raw-output
    # balanced MAE criterion as x10-x500.
    best = (
        df.sort_values([
            "balanced_mae",
            "epoch",
            "weight_type"
        ])
        .groupby("target", as_index=False)
        .first()
    )
    best.to_csv(
        OUT / "selected_x0_checkpoints.csv",
        index=False
    )
    chosen = {}
    for row in best.itertuples():
        path = checkpoint(
            int(row.epoch),
            row.weight_type
        )
        chosen[str(float(row.target))] = {
            "epoch": int(row.epoch),
            "weight_type": row.weight_type,
            "sha256": sha256(path)
        }
    if SELECTION.exists():
        if E.read_json(SELECTION) != chosen:
            raise RuntimeError(
                "Existing x0 selection changed. "
                "Preserve previous results."
            )
    E.write_json(
        chosen,
        SELECTION
    )
    print("\nSELECTED X0 CHECKPOINTS")
    print(
        best[[
            "target",
            "epoch",
            "weight_type",
            "balanced_mae",
            "clipped_balanced_mae"
        ]].to_string(index=False)
    )


def selections():
    selected = E.read_json(SELECTION)
    for c in TARGETS:
        row = selected[str(c)]
        path = checkpoint(
            row["epoch"],
            row["weight_type"]
        )
        if sha256(path) != row["sha256"]:
            raise RuntimeError(
                f"Checkpoint changed for target {c}"
            )
    return selected

# ============================================================
# DIRECT GAN GENERATION
# NO DIFFUSION
# ============================================================


def no_diffusion(
    pipe,
    initial,
    start_t,
    target=None,
    guidance_scale=0.0,
    seed=0
):
    if (
        start_t != 0
        or pipe is not None
        or guidance_scale != 0
    ):
        raise ValueError(
            "This function is strictly for x0."
        )
    E.sync()
    start = time.perf_counter()
    final = initial.detach().clamp(-1, 1)
    E.sync()
    elapsed = time.perf_counter() - start
    if not torch.isfinite(initial).all():
        raise FloatingPointError(
            "Non-finite x0 GAN output"
        )
    final = final.cpu()
    m = E.margins(final)
    return {
        "final": final,
        "trajectory": [{
            "timestep": -1,
            "raw_margins": m,
            "predicted_clean_margins": m
        }],
        "diffusion_seconds": 0.0,
        "forward_passes": 0,
        "backward_passes": 0,
        "output_clipping_seconds": elapsed
    }


def x0_folder(c):
    return (
        OUT / "main" / "x0" / E.tag(c)
    )


def generate():
    selected = selections()
    old_reverse = E.reverse_diffusion
    old_load = E.load_generator
    old_selection = E.SELECTED_CHECKPOINTS.copy()
    E.SELECTED_CHECKPOINTS[0] = {
        c: (
            selected[str(c)]["epoch"],
            selected[str(c)]["weight_type"]
        )
        for c in TARGETS
    }
    E.reverse_diffusion = no_diffusion
    E.load_generator = (
        lambda t, c:
        load_generator(
            *E.SELECTED_CHECKPOINTS[t][c]
        )
    )
    try:
        for c in TARGETS:
            E.generate_condition(
                pipe=None,
                method="gan",
                target=c,
                folder=x0_folder(c),
                n_images=E.N_IMAGES,
                batch_size=TEST_BATCH,
                base_seed=E.TEST_SEED,
                timestep=0,
                guidance_scale=0.0
            )
    finally:
        E.reverse_diffusion = old_reverse
        E.load_generator = old_load
        E.SELECTED_CHECKPOINTS = old_selection

# ============================================================
# COMPARE ALL NINE METHODS
# ============================================================


def compare():
    selections()
    manifest = E.read_json(
        OLD / "main_manifest.json"
    )
    if (
        manifest["batch_size"] != TEST_BATCH
        or manifest["n_images"] != E.N_IMAGES
    ):
        raise RuntimeError(
            "Old experiment settings "
            "do not match x0."
        )
    for c in TARGETS:
        data = E.read_condition(
            x0_folder(c)
        )
        assert len(data["final"]) == E.N_IMAGES
    E.write_json(
        manifest,
        OUT / "main_manifest.json"
    )
    E.OUTPUT = OUT
    E.TIMESTEPS = [0] + list(E.TIMESTEPS)
    E.METHODS = ["x0"] + list(E.METHODS)

    # Reuse all 512 previously generated images.
    # New analysis goes into x0_baseline.
    E.gan_folder = lambda t, c: (
        x0_folder(c)
        if t == 0
        else OLD / "main" / f"x{t}" / E.tag(c)
    )
    E.guided_folder = lambda c, s: (
        OLD / "main" / "guided"
        / E.tag(c)
        / E.scale_tag(s)
    )
    E.standard_folder = lambda: (
        OLD / "main" / "standard"
    )
    old_plot = E.plot_experiment2

    def plot_nine(
        df,
        summary,
        visual,
        output
    ):

        # Reuse all previous plotting functions.
        old_plot(
            df,
            summary,
            visual,
            output
        )

        # Replace the eight-panel response figure
        # with a nine-panel version.
        fig, axes = E.plt.subplots(
            3, 3,
            figsize=(12, 10),
            sharex=True,
            sharey=True
        )
        for ax, name in zip(
            axes.flat,
            E.METHODS
        ):
            d = df[
                df.method == name
            ].sort_values("target")
            ax.plot(
                TARGETS,
                TARGETS,
                "k--",
                label="Target"
            )
            for channel, label in [
                ("gr", "G-R"),
                ("gb", "G-B")
            ]:
                ax.errorbar(
                    d.target,
                    d[f"final_{channel}_mean"],
                    yerr=d[f"final_{channel}_sem"],
                    color=E.COLORS[channel],
                    marker="o",
                    label=label
                )
            ax.set_title(name)
            ax.set_xticks(TARGETS)
            ax.grid(alpha=0.2)
        axes[0, 0].legend()
        fig.supxlabel(
            "Requested green margin"
        )
        fig.supylabel(
            "Achieved green margin"
        )
        fig.tight_layout()
        E.save_figure(
            fig,
            output / "fig1_final_color_response"
        )
    E.plot_experiment2 = plot_nine

    # Use the exact original evaluation functions
    # for color metrics, FID, KID, LPIPS,
    # histograms and inference speed.
    E.run_experiment2()

# ============================================================
# COMMAND LINE
# ============================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        required=True,
        choices=[
            "train",
            "screen",
            "generate",
            "compare",
            "all"
        ]
    )
    args = parser.parse_args()
    OUT.mkdir(
        parents=True,
        exist_ok=True
    )
    print(
        f"Device: {DEVICE}",
        flush=True
    )
    print(
        f"x0 output: {OUT}",
        flush=True
    )
    if args.phase in ("train", "all"):
        train()
    if args.phase in ("screen", "all"):
        screen()
    if args.phase in ("generate", "all"):
        generate()
    if args.phase in ("compare", "all"):
        compare()

if __name__ == "__main__":
    main()
