import os
import math
import copy
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

# ============================================================
# SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 64
EPOCHS = 20
LR = 1e-3

LATENT_DIM = 100
STYLE_DIM = 128

# Train existing x300 first, followed by new models
TIMESTEPS = [300, 10, 25, 50, 100, 500]

MIN_MARGIN = 0.0
MAX_MARGIN = 0.3
LAMBDA_GREEN = 5.0

R1_GAMMA = 0.01
R1_INTERVAL = 16

PL_WEIGHT = 0.0
PL_INTERVAL = 4

EMA_KIMG = 10.0

SEED = 42

EVAL_MARGINS = [0.0, 0.1, 0.2, 0.3]
EVAL_IMAGES = 64

MODEL_NAMES = [
    "generator",
    "generator_ema",
    "discriminator"
]

# ============================================================
# EQUALIZED LEARNING RATE
# ============================================================


class EqualLinear(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        lr_mul=1.0,
        bias_init=0.0
    ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_dim, in_dim) / lr_mul
        )
        self.bias = nn.Parameter(
            torch.full((out_dim,), float(bias_init))
        )
        self.scale = lr_mul / math.sqrt(in_dim)
        self.lr_mul = lr_mul

    def forward(self, x):
        return F.linear(
            x,
            self.weight * self.scale,
            self.bias * self.lr_mul
        )


class EqualConv(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        k=3,
        bias=True
    ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_ch, in_ch, k, k)
        )
        self.bias = (
            nn.Parameter(torch.zeros(out_ch))
            if bias else None
        )
        self.scale = 1 / math.sqrt(in_ch * k * k)
        self.padding = k // 2

    def forward(self, x):
        return F.conv2d(
            x,
            self.weight * self.scale,
            self.bias,
            padding=self.padding
        )


def activate(x):
    return F.leaky_relu(x, 0.2) * math.sqrt(2)

# ============================================================
# FILTERED UPSAMPLING AND DOWNSAMPLING
# ============================================================


class Blur(nn.Module):
    def __init__(self):
        super().__init__()
        f = torch.tensor([1., 3., 3., 1.])
        kernel = f[:, None] * f[None, :]
        self.register_buffer(
            "kernel",
            (kernel / kernel.sum())[None, None]
        )

    def forward(self, x):
        kernel = self.kernel.to(
            dtype=x.dtype
        ).expand(x.shape[1], 1, 4, 4)
        return F.conv2d(
            F.pad(x, (1, 2, 1, 2)),
            kernel,
            groups=x.shape[1]
        )


class Upsample(nn.Module):
    def __init__(self):
        super().__init__()
        self.blur = Blur()

    def forward(self, x):
        x = F.interpolate(
            x,
            scale_factor=2,
            mode="nearest"
        )
        return self.blur(x)


class Downsample(nn.Module):
    def __init__(self):
        super().__init__()
        self.blur = Blur()

    def forward(self, x):
        return self.blur(x)[:, :, ::2, ::2]

# ============================================================
# MODULATED CONVOLUTION
# ============================================================


class ModulatedConv(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        style_dim,
        k=3,
        demod=True
    ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_ch, in_ch, k, k)
        )
        self.scale = 1 / math.sqrt(in_ch * k * k)
        self.affine = EqualLinear(
            style_dim,
            in_ch,
            bias_init=1.0
        )
        self.padding = k // 2
        self.demod = demod

    def forward(self, x, w):
        style = self.affine(w)
        weight = self.weight * self.scale
        y = F.conv2d(
            x * style[:, :, None, None],
            weight,
            padding=self.padding
        )
        if self.demod:
            d = torch.rsqrt(
                F.linear(
                    style.square(),
                    weight.square().sum((2, 3))
                ) + 1e-8
            )
            y = y * d[:, :, None, None]
        return y

# ============================================================
# STYLEGAN2 CONVOLUTIONAL LAYER
# ============================================================


class StyleConv(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        style_dim,
        resolution
    ):
        super().__init__()
        self.conv = ModulatedConv(
            in_ch,
            out_ch,
            style_dim
        )
        self.noise_strength = nn.Parameter(
            torch.zeros(())
        )
        self.bias = nn.Parameter(
            torch.zeros(out_ch)
        )
        self.register_buffer(
            "fixed_noise",
            torch.randn(
                1, 1,
                resolution,
                resolution
            )
        )

    def forward(self, x, w, noise_mode):
        x = self.conv(x, w)
        if noise_mode == "random":
            noise = torch.randn(
                x.shape[0],
                1,
                *x.shape[2:],
                device=x.device,
                dtype=x.dtype
            )
        else:
            noise = self.fixed_noise.to(
                dtype=x.dtype
            )
        x = (
            x
            + self.noise_strength * noise
            + self.bias[None, :, None, None]
        )
        return activate(x)

# ============================================================
# TO RGB
# ============================================================


class ToRGB(nn.Module):
    def __init__(self, in_ch, style_dim):
        super().__init__()
        self.conv = ModulatedConv(
            in_ch,
            3,
            style_dim,
            k=1,
            demod=False
        )
        self.bias = nn.Parameter(
            torch.zeros(3)
        )

    def forward(self, x, w):
        return (
            self.conv(x, w)
            + self.bias[None, :, None, None]
        )

# ============================================================
# STYLEGAN2 SYNTHESIS BLOCK
# ============================================================


class StyleBlock(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        style_dim,
        resolution
    ):
        super().__init__()
        self.up = Upsample()
        self.conv1 = StyleConv(
            in_ch,
            out_ch,
            style_dim,
            resolution
        )
        self.conv2 = StyleConv(
            out_ch,
            out_ch,
            style_dim,
            resolution
        )
        self.rgb = ToRGB(
            out_ch,
            style_dim
        )

    def forward(self, x, rgb, ws, noise_mode):
        x = self.conv1(
            self.up(x),
            ws[:, 0],
            noise_mode
        )
        x = self.conv2(
            x,
            ws[:, 1],
            noise_mode
        )
        rgb = (
            self.up(rgb)
            + self.rgb(x, ws[:, 2])
        )
        return x, rgb

# ============================================================
# STYLEGAN2 GENERATOR
# ============================================================


class Generator(nn.Module):
    def __init__(
        self,
        latent_dim=LATENT_DIM,
        style_dim=STYLE_DIM
    ):
        super().__init__()

        # Learnable green-condition embedding
        self.condition = EqualLinear(1, 16)

        # Mapping network
        dims = [
            latent_dim + 16,
            style_dim,
            style_dim,
            style_dim,
            style_dim
        ]
        self.mapping = nn.ModuleList([
            EqualLinear(a, b, lr_mul=0.01)
            for a, b in zip(
                dims[:-1],
                dims[1:]
            )
        ])

        # Learned constant
        self.constant = nn.Parameter(
            torch.randn(1, 256, 4, 4)
        )

        # 4 x 4 resolution
        self.first = StyleConv(
            256,
            256,
            style_dim,
            4
        )
        self.first_rgb = ToRGB(
            256,
            style_dim
        )

        # 8 x 8, 16 x 16, 32 x 32
        self.blocks = nn.ModuleList([
            StyleBlock(
                256, 256,
                style_dim, 8
            ),
            StyleBlock(
                256, 128,
                style_dim, 16
            ),
            StyleBlock(
                128, 64,
                style_dim, 32
            )
        ])
        self.num_ws = 11

    def forward(
        self,
        z,
        target,
        noise_mode=None,
        return_ws=False
    ):
        if noise_mode is None:
            noise_mode = (
                "random"
                if self.training
                else "const"
            )

        # Normalize latent noise
        z = z.reshape(z.shape[0], -1)
        z = z * torch.rsqrt(
            z.square().mean(
                dim=1,
                keepdim=True
            ) + 1e-8
        )

        # Normalize target to [-1, 1]
        c = target.reshape(-1, 1)
        c = (
            2 * (c - MIN_MARGIN)
            / (MAX_MARGIN - MIN_MARGIN)
            - 1
        )

        # Embed condition
        c = activate(
            self.condition(c)
        )

        # Mapping network
        w = torch.cat(
            [z, c],
            dim=1
        )
        for layer in self.mapping:
            w = activate(layer(w))
        ws = w[:, None, :].repeat(
            1,
            self.num_ws,
            1
        )
        x = self.constant.expand(
            z.shape[0],
            -1, -1, -1
        )

        # 4 x 4
        x = self.first(
            x,
            ws[:, 0],
            noise_mode
        )
        rgb = self.first_rgb(
            x,
            ws[:, 1]
        )

        # Progressive synthesis
        for i, block in enumerate(self.blocks):
            j = 2 + 3 * i
            x, rgb = block(
                x,
                rgb,
                ws[:, j:j + 3],
                noise_mode
            )

        # No Tanh or clipping:
        # Diffusion states are unbounded.
        if return_ws:
            return rgb, ws
        return rgb

# ============================================================
# RESIDUAL DISCRIMINATOR BLOCK
# ============================================================


class DiscBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = EqualConv(
            in_ch,
            in_ch
        )
        self.conv2 = EqualConv(
            in_ch,
            out_ch
        )
        self.skip = EqualConv(
            in_ch,
            out_ch,
            k=1,
            bias=False
        )
        self.down = Downsample()

    def forward(self, x):
        s = self.down(
            self.skip(x)
        )
        y = activate(
            self.conv1(x)
        )
        y = activate(
            self.conv2(y)
        )
        y = self.down(y)
        return (y + s) / math.sqrt(2)

# ============================================================
# MINIBATCH STANDARD DEVIATION
# ============================================================


class MinibatchStd(nn.Module):
    def forward(self, x):
        n, c, h, w = x.shape
        g = min(n, 4)
        while n % g != 0:
            g -= 1
        y = x.reshape(
            g,
            n // g,
            c,
            h,
            w
        )
        y = torch.sqrt(
            y.var(
                dim=0,
                unbiased=False
            ) + 1e-8
        )
        y = y.mean(
            dim=(1, 2, 3),
            keepdim=True
        )
        y = y.repeat(g, 1, h, w)
        return torch.cat(
            [x, y],
            dim=1
        )

# ============================================================
# STYLEGAN2 DISCRIMINATOR
# ============================================================


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.from_rgb = EqualConv(
            3,
            64,
            k=1
        )
        self.blocks = nn.Sequential(
            DiscBlock(64, 128),
            DiscBlock(128, 256),
            DiscBlock(256, 256)
        )
        self.std = MinibatchStd()
        self.final_conv = EqualConv(
            257,
            256
        )
        self.fc = EqualLinear(
            256 * 4 * 4,
            256
        )
        self.out = EqualLinear(
            256,
            1
        )

    def forward(self, x):
        x = activate(
            self.from_rgb(x)
        )
        x = self.blocks(x)
        x = self.std(x)
        x = activate(
            self.final_conv(x)
        )
        x = x.flatten(1)
        x = activate(
            self.fc(x)
        )
        return self.out(x).flatten()

# ============================================================
# RANDOM LATENT AND TARGET MARGIN
# ============================================================


def sample_inputs(n):
    z = torch.randn(
        n,
        LATENT_DIM,
        1,
        1,
        device=DEVICE
    )
    c = (
        MIN_MARGIN
        + (MAX_MARGIN - MIN_MARGIN)
        * torch.rand(
            n,
            device=DEVICE
        )
    )
    return z, c

# ============================================================
# GREEN CONDITIONING LOSS
# ============================================================


def channel_diffs(x):
    r, g, b = x.mean(
        dim=(2, 3)
    ).unbind(dim=1)
    return g - r, g - b


def green_loss(x, c):
    gr, gb = channel_diffs(x)
    return (
        F.relu(c - gr)
        + F.relu(c - gb)
    ).mean()

# ============================================================
# EXPONENTIAL MOVING AVERAGE
# ============================================================


@torch.no_grad()
def update_ema(ema, model, n):
    beta = 0.5 ** (
        n / (EMA_KIMG * 1000)
    )
    for p_ema, p in zip(
        ema.parameters(),
        model.parameters()
    ):
        p_ema.lerp_(p, 1 - beta)
    for b_ema, b in zip(
        ema.buffers(),
        model.buffers()
    ):
        b_ema.copy_(b)

# ============================================================
# OUTPUT DIRECTORY FOR EACH TIMESTEP
# ============================================================


def get_output_dir(timestep):

    # Preserve the existing x300 folder name.
    if timestep == 300:
        return ROOT / "stylegan2_xt_green"
    return ROOT / (
        f"stylegan2_xt_green_t{timestep}"
    )

# ============================================================
# ATOMIC CHECKPOINT SAVE
# ============================================================


def atomic_save(obj, path):
    path = Path(path)
    temporary_path = path.with_name(
        path.name + ".tmp"
    )
    torch.save(
        obj,
        temporary_path
    )
    os.replace(
        temporary_path,
        path
    )

# ============================================================
# TRAINING CONFIGURATION
# ============================================================


def get_config(timestep):
    return {
        "timestep": timestep,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "latent_dim": LATENT_DIM,
        "style_dim": STYLE_DIM,
        "min_margin": MIN_MARGIN,
        "max_margin": MAX_MARGIN,
        "lambda_green": LAMBDA_GREEN,
        "r1_gamma": R1_GAMMA,
        "r1_interval": R1_INTERVAL,
        "pl_weight": PL_WEIGHT,
        "pl_interval": PL_INTERVAL,
        "ema_kimg": EMA_KIMG,
        "seed": SEED
    }

# ============================================================
# FIND PREVIOUSLY SAVED EPOCHS
# ============================================================


def find_saved_epochs(output_dir, prefix):
    epochs = set()
    for path in output_dir.glob(
        f"{prefix}_epoch_*.pt"
    ):
        try:
            epoch = int(
                path.stem.rsplit("_", 1)[1]
            )
            epochs.add(epoch)
        except ValueError:
            continue
    return epochs

# ============================================================
# SAVE INDIVIDUAL MODEL WEIGHTS
# ============================================================


def save_model_weights(
    output_dir,
    epoch,
    G,
    D,
    G_ema,
    missing_only=False
):
    for name, model in [
        ("generator", G),
        ("generator_ema", G_ema),
        ("discriminator", D)
    ]:
        path = output_dir / (
            f"{name}_epoch_{epoch}.pt"
        )
        if missing_only and path.exists():
            continue
        atomic_save(
            model.state_dict(),
            path
        )

# ============================================================
# SAVE COMPLETE RESUMABLE CHECKPOINT
# ============================================================


def save_checkpoint(
    output_dir,
    timestep,
    epoch,
    step,
    G,
    D,
    G_ema,
    opt_G,
    opt_D,
    pl_mean,
    fixed_z
):
    checkpoint = {
        "config": get_config(timestep),
        "epoch": epoch,
        "step": step,
        "G": G.state_dict(),
        "D": D.state_dict(),
        "G_ema": G_ema.state_dict(),
        "opt_G": opt_G.state_dict(),
        "opt_D": opt_D.state_dict(),
        "pl_mean": pl_mean.detach().cpu(),
        "fixed_z": fixed_z.detach().cpu(),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": (
            torch.cuda.get_rng_state_all()
            if DEVICE == "cuda"
            else None
        )
    }
    path = (
        output_dir / "latest_checkpoint.pt"
    )

    # Save complete training state first.
    # The previous checkpoint is protected until
    # the new checkpoint is fully written.
    atomic_save(
        checkpoint,
        path
    )

    # Save individual weights for inference.
    save_model_weights(
        output_dir,
        epoch,
        G,
        D,
        G_ema
    )
    print(
        f"Saved complete checkpoint: {path}",
        flush=True
    )

# ============================================================
# AUTOMATIC RESUME
# ============================================================


def restore_checkpoint(
    output_dir,
    timestep,
    G,
    D,
    G_ema,
    opt_G,
    opt_D,
    fixed_z,
    batches_per_epoch,
    allow_weights_only=False
):
    checkpoint_path = (
        output_dir / "latest_checkpoint.pt"
    )
    pl_mean = torch.zeros(
        (),
        device=DEVICE
    )
    saved_epochs = {
        prefix: find_saved_epochs(
            output_dir,
            prefix
        )
        for prefix in MODEL_NAMES
    }
    all_saved_epochs = set().union(
        *saved_epochs.values()
    )

    # ========================================================
    # CASE 1: COMPLETE CHECKPOINT EXISTS
    # ========================================================
    if checkpoint_path.exists():
        print(
            "\nComplete checkpoint found."
        )
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )
        required_keys = [
            "epoch",
            "step",
            "G",
            "D",
            "G_ema",
            "opt_G",
            "opt_D",
            "pl_mean",
            "fixed_z",
            "rng_cpu",
            "rng_cuda"
        ]
        missing_keys = [
            key
            for key in required_keys
            if key not in checkpoint
        ]
        if missing_keys:
            raise RuntimeError(
                "Incomplete checkpoint. "
                f"Missing keys: {missing_keys}"
            )

        # Check metadata for newly created checkpoints.
        # Your existing x300 checkpoint does not have
        # this metadata, so it remains compatible.
        if "config" in checkpoint:
            expected = get_config(
                timestep
            )
            stored = checkpoint["config"]
            for key, value in expected.items():
                if stored.get(key) != value:
                    raise RuntimeError(
                        f"Checkpoint configuration "
                        f"mismatch for {key}: "
                        f"saved={stored.get(key)}, "
                        f"current={value}"
                    )
        else:
            print(
                "Loading legacy checkpoint format."
            )
        start_epoch = int(
            checkpoint["epoch"]
        )
        step = int(
            checkpoint["step"]
        )

        # Do not silently overwrite a newer weight file.
        if (
            all_saved_epochs
            and max(all_saved_epochs) > start_epoch
        ):
            raise RuntimeError(
                "Individual weight files are newer "
                "than the complete checkpoint. "
                "Stopping to avoid overwriting "
                "existing training results."
            )

        # Restore all models
        G.load_state_dict(
            checkpoint["G"],
            strict=True
        )
        D.load_state_dict(
            checkpoint["D"],
            strict=True
        )
        G_ema.load_state_dict(
            checkpoint["G_ema"],
            strict=True
        )

        # Restore Adam optimizer states
        opt_G.load_state_dict(
            checkpoint["opt_G"]
        )
        opt_D.load_state_dict(
            checkpoint["opt_D"]
        )

        # Restore additional training state
        pl_mean = checkpoint[
            "pl_mean"
        ].to(DEVICE)
        fixed_z = checkpoint[
            "fixed_z"
        ].to(DEVICE)

        # Restore random-number states
        torch.set_rng_state(
            checkpoint["rng_cpu"]
        )
        if (
            DEVICE == "cuda"
            and checkpoint["rng_cuda"]
            is not None
        ):
            saved_cuda_rng = checkpoint[
                "rng_cuda"
            ]
            if (
                len(saved_cuda_rng)
                == torch.cuda.device_count()
            ):
                torch.cuda.set_rng_state_all(
                    saved_cuda_rng
                )
            else:
                print(
                    "Warning: CUDA device count changed. "
                    "CUDA RNG state cannot be restored "
                    "exactly."
                )

        # Recover any individual weight files missing
        # due to interruption after the full save.
        save_model_weights(
            output_dir,
            start_epoch,
            G,
            D,
            G_ema,
            missing_only=True
        )
        print(
            f"Resuming x{timestep} "
            f"after epoch {start_epoch}"
        )
        print(
            f"Global training step: {step}"
        )
        print(
            "Restored generator, discriminator, EMA, "
            "optimizers and RNG states."
        )
        return (
            start_epoch,
            step,
            pl_mean,
            fixed_z
        )

    # ========================================================
    # CASE 2: INDIVIDUAL MODEL WEIGHTS EXIST,
    # BUT COMPLETE CHECKPOINT IS MISSING
    # ========================================================
    if all_saved_epochs:
        if not allow_weights_only:
            raise RuntimeError(
                f"Existing model weights found in "
                f"{output_dir}, but "
                f"latest_checkpoint.pt is missing.\n"
                "For safety, training has stopped.\n"
                "Use --allow-weights-only-resume "
                "to resume with fresh optimizer states."
            )
        common_epochs = set.intersection(
            *saved_epochs.values()
        )
        if not common_epochs:
            raise RuntimeError(
                "No epoch contains a complete set "
                "of generator, EMA and discriminator "
                "weights."
            )
        start_epoch = max(
            common_epochs
        )
        if max(all_saved_epochs) > start_epoch:
            raise RuntimeError(
                "Newer incomplete weight files exist. "
                "Stopping to avoid overwriting them."
            )
        G.load_state_dict(
            torch.load(
                output_dir
                / f"generator_epoch_{start_epoch}.pt",
                map_location="cpu",
                weights_only=True
            ),
            strict=True
        )
        D.load_state_dict(
            torch.load(
                output_dir
                / f"discriminator_epoch_{start_epoch}.pt",
                map_location="cpu",
                weights_only=True
            ),
            strict=True
        )
        G_ema.load_state_dict(
            torch.load(
                output_dir
                / f"generator_ema_epoch_{start_epoch}.pt",
                map_location="cpu",
                weights_only=True
            ),
            strict=True
        )
        step = (
            start_epoch * batches_per_epoch
        )
        print("\nWARNING:")
        print(
            "Resuming from model weights only."
        )
        print(
            "Adam optimizer states and previous "
            "RNG states are unavailable."
        )
        print(
            f"Continuing after epoch {start_epoch}."
        )
        return (
            start_epoch,
            step,
            pl_mean,
            fixed_z
        )

    # ========================================================
    # CASE 3: NEW EXPERIMENT
    # ========================================================
    print(
        f"No previous checkpoint for x{timestep}."
    )
    print(
        "Starting training from scratch."
    )
    return (
        0,
        0,
        pl_mean,
        fixed_z
    )

# ============================================================
# EVALUATE ORIGINAL AND EMA GENERATORS
# ============================================================


@torch.no_grad()
def evaluate(
    G,
    G_ema,
    fixed_z,
    timestep,
    epoch,
    output_dir
):
    G.eval()
    G_ema.eval()
    print("\n" + "=" * 65)
    print(
        f"EVALUATION: x{timestep}, Epoch {epoch}"
    )
    print("=" * 65)
    for margin in EVAL_MARGINS:
        c = torch.full(
            (fixed_z.shape[0],),
            margin,
            device=DEVICE
        )
        print(
            f"\nTarget margin: {margin:.2f}"
        )
        for name, model, prefix in [
            ("Original", G, "xt"),
            ("EMA", G_ema, "xt_ema")
        ]:
            x = model(
                fixed_z,
                c,
                noise_mode="const"
            )
            gr, gb = channel_diffs(x)
            achieved = torch.minimum(
                gr,
                gb
            )
            success = (
                (achieved >= c)
                .float()
                .mean()
                .item()
                * 100
            )
            mae = (
                (achieved - c)
                .abs()
                .mean()
                .item()
            )
            print(
                f"{name:8s} | "
                f"G-R: {gr.mean():.6f} | "
                f"G-B: {gb.mean():.6f}"
            )
            print(
                f"  Min margin: "
                f"{achieved.mean():.6f} | "
                f"Success: {success:.1f}% | "
                f"MAE: {mae:.6f}"
            )
            print(
                f"  Std: {x.std():.4f} | "
                f"Outside [-1,1]: "
                f"{(x.abs() > 1).float().mean():.4f}"
            )

            # Clipping is used only for visualization.
            # Raw tensors remain unbounded.
            save_image(
                (x.clamp(-1, 1) + 1) / 2,
                output_dir / (
                    f"{prefix}_epoch_{epoch}"
                    f"_margin_{margin:.1f}.png"
                ),
                nrow=8
            )
    G.train()

# ============================================================
# TRAIN ONE TIMESTEP
# ============================================================


def train_one_timestep(
    timestep,
    target_epochs,
    dataset,
    scheduler,
    allow_weights_only=False
):
    output_dir = get_output_dir(
        timestep
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )
    print("\n" + "#" * 75)
    print(
        f"TRAINING STYLEGAN AT x{timestep}"
    )
    print(
        f"Target epoch: {target_epochs}"
    )
    print(
        f"Output directory: {output_dir}"
    )
    print("#" * 75)

    # ========================================================
    # RESET SEED FOR EACH INDEPENDENT EXPERIMENT
    # ========================================================
    torch.manual_seed(SEED)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(SEED)

    # ========================================================
    # DATA LOADER
    # ========================================================
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE == "cuda")
    )

    # ========================================================
    # INITIALIZE INDEPENDENT GAN
    # ========================================================
    G = Generator().to(DEVICE)
    D = Discriminator().to(DEVICE)
    G_ema = copy.deepcopy(G)
    G_ema.eval()
    G_ema.requires_grad_(False)

    # ========================================================
    # OPTIMIZERS
    # ========================================================
    opt_G = torch.optim.Adam(
        G.parameters(),
        lr=LR,
        betas=(0., .99)
    )
    opt_D = torch.optim.Adam(
        D.parameters(),
        lr=LR,
        betas=(0., .99)
    )

    # ========================================================
    # FIXED LATENTS FOR EVALUATION
    # ========================================================
    fixed_z = torch.randn(
        EVAL_IMAGES,
        LATENT_DIM,
        1,
        1,
        generator=torch.Generator().manual_seed(
            123
        )
    ).to(DEVICE)

    # ========================================================
    # AUTOMATIC RESUME OR START FROM SCRATCH
    # ========================================================
    (
        start_epoch,
        step,
        pl_mean,
        fixed_z
    ) = restore_checkpoint(
        output_dir=output_dir,
        timestep=timestep,
        G=G,
        D=D,
        G_ema=G_ema,
        opt_G=opt_G,
        opt_D=opt_D,
        fixed_z=fixed_z,
        batches_per_epoch=len(loader),
        allow_weights_only=allow_weights_only
    )

    # ========================================================
    # SKIP COMPLETED EXPERIMENTS
    # ========================================================
    if start_epoch >= target_epochs:
        print(
            f"\nx{timestep} already completed "
            f"{start_epoch} epochs."
        )
        print(
            "Skipping this experiment."
        )
        return start_epoch
    print("\nTraining configuration:")
    print(
        "CIFAR images:",
        len(dataset)
    )
    print(
        "Batches per epoch:",
        len(loader)
    )
    print(
        "First epoch:",
        start_epoch + 1
    )
    print(
        "Final epoch:",
        target_epochs
    )
    print(
        "Generator parameters:",
        sum(
            p.numel()
            for p in G.parameters()
        )
    )
    print(
        "Discriminator parameters:",
        sum(
            p.numel()
            for p in D.parameters()
        )
    )

    # ========================================================
    # TRAINING LOOP
    # ========================================================
    for epoch in range(
        start_epoch + 1,
        target_epochs + 1
    ):
        epoch_start = time.time()
        totals = torch.zeros(
            4,
            device=DEVICE
        )
        seen = 0
        G.train()
        D.train()
        print("\n" + "=" * 75)
        print(
            f"x{timestep} | "
            f"EPOCH {epoch}/{target_epochs}"
        )
        print("=" * 75)
        for batch_idx, (clean, _) in enumerate(
            loader
        ):
            step += 1
            clean = clean.to(
                DEVICE,
                non_blocking=True
            )
            n = clean.shape[0]

            # =================================================
            # GENERATE REAL DIFFUSION STATE AT THIS TIMESTEP
            # =================================================
            t = torch.full(
                (n,),
                timestep,
                dtype=torch.long,
                device=DEVICE
            )
            noise = torch.randn_like(
                clean
            )
            real = scheduler.add_noise(
                clean,
                noise,
                t
            )

            # No clipping or rescaling of noisy states.
            # =================================================
            # TRAIN DISCRIMINATOR
            # =================================================
            D.requires_grad_(True)
            opt_D.zero_grad(
                set_to_none=True
            )
            z, c = sample_inputs(n)
            with torch.no_grad():
                fake = G(z, c)
            loss_D = (
                F.softplus(
                    -D(real)
                ).mean()
                + F.softplus(
                    D(fake)
                ).mean()
            )
            loss_D.backward()

            # =================================================
            # R1 DISCRIMINATOR REGULARIZATION
            # =================================================
            if (
                step % R1_INTERVAL == 0
                and R1_GAMMA > 0
            ):
                r = real[
                    :min(16, n)
                ]
                r = (
                    r.detach()
                    .requires_grad_(True)
                )
                grad = torch.autograd.grad(
                    D(r).sum(),
                    r,
                    create_graph=True
                )[0]
                r1 = (
                    grad.square()
                    .flatten(1)
                    .sum(1)
                    .mean()
                )
                r1_penalty = (
                    0.5
                    * R1_GAMMA
                    * R1_INTERVAL
                    * r1
                )
                r1_penalty.backward()
            opt_D.step()

            # =================================================
            # TRAIN GENERATOR
            # =================================================
            D.requires_grad_(False)
            opt_G.zero_grad(
                set_to_none=True
            )
            z, c = sample_inputs(n)
            fake = G(z, c)

            # Adversarial realism objective
            realism = F.softplus(
                -D(fake)
            ).mean()

            # Green condition objective
            green = green_loss(
                fake,
                c
            )

            # Total generator objective
            loss_G = (
                realism
                + LAMBDA_GREEN * green
            )
            loss_G.backward()

            # =================================================
            # OPTIONAL PATH-LENGTH REGULARIZATION
            # =================================================
            if (
                PL_WEIGHT > 0
                and step % PL_INTERVAL == 0
            ):
                z_pl, c_pl = sample_inputs(
                    max(1, n // 4)
                )
                img, ws = G(
                    z_pl,
                    c_pl,
                    return_ws=True
                )
                pl_noise = (
                    torch.randn_like(img)
                    / math.sqrt(
                        img.shape[2]
                        * img.shape[3]
                    )
                )
                grad = torch.autograd.grad(
                    (img * pl_noise).sum(),
                    ws,
                    create_graph=True
                )[0]
                lengths = torch.sqrt(
                    grad.square()
                    .sum(2)
                    .mean(1)
                    + 1e-8
                )
                pl_mean = pl_mean.lerp(
                    lengths.detach().mean(),
                    0.01
                )
                pl = (
                    lengths - pl_mean
                ).square().mean()
                (
                    PL_WEIGHT
                    * PL_INTERVAL
                    * pl
                ).backward()
            opt_G.step()
            D.requires_grad_(True)

            # =================================================
            # UPDATE EMA
            # =================================================
            update_ema(
                G_ema,
                G,
                n
            )

            # =================================================
            # RECORD LOSSES
            # =================================================
            values = torch.stack([
                loss_D.detach(),
                realism.detach(),
                green.detach(),
                loss_G.detach()
            ])
            totals += n * values
            seen += n

            # =================================================
            # TRAINING LOG
            # =================================================
            if batch_idx % 100 == 0:
                d, r, g, total = values.tolist()
                print(
                    f"x{timestep} | "
                    f"Epoch {epoch}/{target_epochs} | "
                    f"Batch {batch_idx}/{len(loader)} | "
                    f"D: {d:.4f} | "
                    f"Realism: {r:.4f} | "
                    f"Green: {g:.4f} | "
                    f"G Total: {total:.4f}",
                    flush=True
                )

        # ====================================================
        # END-OF-EPOCH EVALUATION
        # ====================================================
        evaluate(
            G,
            G_ema,
            fixed_z,
            timestep,
            epoch,
            output_dir
        )

        # ====================================================
        # REAL DIFFUSION STATE STATISTICS
        # ====================================================
        print(
            f"\nReal x{timestep} (last batch) | "
            f"Std: {real.std():.4f} | "
            f"Outside [-1,1]: "
            f"{(real.abs() > 1).float().mean():.4f}"
        )
        d, r, g, total = (
            totals / seen
        ).tolist()
        print(
            f"\nx{timestep} | "
            f"Epoch {epoch} averages"
        )
        print(f"D:       {d:.6f}")
        print(f"Realism: {r:.6f}")
        print(f"Green:   {g:.6f}")
        print(f"G Total: {total:.6f}")

        # ====================================================
        # SAVE FULL RESUMABLE CHECKPOINT
        # ====================================================
        save_checkpoint(
            output_dir=output_dir,
            timestep=timestep,
            epoch=epoch,
            step=step,
            G=G,
            D=D,
            G_ema=G_ema,
            opt_G=opt_G,
            opt_D=opt_D,
            pl_mean=pl_mean,
            fixed_z=fixed_z
        )
        elapsed = (
            time.time() - epoch_start
        )
        print(
            f"Epoch time: {elapsed:.1f} seconds",
            flush=True
        )
        print(
            f"x{timestep} Epoch {epoch} complete.",
            flush=True
        )
    print("\n" + "#" * 75)
    print(
        f"x{timestep} TRAINING COMPLETE"
    )
    print(
        f"Completed epochs: {target_epochs}"
    )
    print(
        f"Results saved to: {output_dir}"
    )
    print("#" * 75)
    return target_epochs

# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train conditional StyleGAN models "
            "at multiple diffusion timesteps."
        )
    )
    parser.add_argument(
        "--timesteps",
        nargs="+",
        type=int,
        default=TIMESTEPS,
        help=(
            "Diffusion timesteps to train."
        )
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=(
            "Target total epochs for each model."
        )
    )
    parser.add_argument(
        "--x300-epochs",
        type=int,
        default=None,
        help=(
            "Optional independent target epoch "
            "for the existing x300 model."
        )
    )
    parser.add_argument(
        "--allow-weights-only-resume",
        action="store_true",
        help=(
            "Allow resuming from individual "
            "model weights if the complete "
            "training checkpoint is missing."
        )
    )
    return parser.parse_args()

# ============================================================
# MAIN: TRAIN ALL TIMESTEPS SEQUENTIALLY
# ============================================================


def main():
    from diffusers import DDPMScheduler
    args = parse_args()

    # Remove repeated timesteps without changing order
    timesteps = list(
        dict.fromkeys(args.timesteps)
    )
    if args.epochs < 1:
        raise ValueError(
            "Epoch count must be positive."
        )
    if (
        args.x300_epochs is not None
        and args.x300_epochs < 1
    ):
        raise ValueError(
            "x300 epoch count must be positive."
        )

    # ========================================================
    # GPU SETTINGS
    # ========================================================
    print("=" * 75)
    print(
        "MULTI-TIMESTEP STYLEGAN TRAINING"
    )
    print("=" * 75)
    print("Device:", DEVICE)
    if DEVICE == "cuda":
        torch.backends.cudnn.benchmark = True
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )
    print(
        "Selected timesteps:",
        timesteps
    )
    print(
        "Default target epochs:",
        args.epochs
    )
    print(
        "Batch size:",
        BATCH_SIZE
    )
    print(
        "Green loss weight:",
        LAMBDA_GREEN
    )

    # ========================================================
    # LOAD CIFAR-10 ONLY ONCE
    # ========================================================
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])
    dataset = datasets.CIFAR10(
        root=str(ROOT / "data"),
        train=True,
        download=True,
        transform=transform
    )
    print(
        f"Loaded {len(dataset)} CIFAR-10 images."
    )

    # ========================================================
    # LOAD DIFFUSION SCHEDULER ONLY ONCE
    # ========================================================
    scheduler = DDPMScheduler.from_pretrained(
        "google/ddpm-cifar10-32"
    )
    max_timestep = (
        scheduler.config.num_train_timesteps - 1
    )
    for timestep in timesteps:
        if not 0 <= timestep <= max_timestep:
            raise ValueError(
                f"Invalid timestep: {timestep}. "
                f"Allowed range: 0-{max_timestep}"
            )

    # ========================================================
    # PRINT EXPERIMENT PLAN
    # ========================================================
    plan = []
    print("\nTraining plan:")
    for timestep in timesteps:
        target_epochs = args.epochs
        if (
            timestep == 300
            and args.x300_epochs is not None
        ):
            target_epochs = args.x300_epochs
        plan.append(
            (timestep, target_epochs)
        )
        print(
            f"x{timestep:<4} | "
            f"Train to epoch {target_epochs:<4} | "
            f"{get_output_dir(timestep).name}"
        )

    # ========================================================
    # RUN EXPERIMENTS SEQUENTIALLY
    # ========================================================
    completed = []
    total_start = time.time()
    try:
        for timestep, target_epochs in plan:
            final_epoch = train_one_timestep(
                timestep=timestep,
                target_epochs=target_epochs,
                dataset=dataset,
                scheduler=scheduler,
                allow_weights_only=(
                    args.allow_weights_only_resume
                )
            )
            completed.append({
                "timestep": timestep,
                "completed_epochs": final_epoch
            })

            # Release cached GPU memory before
            # initializing the next independent model.
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
    except KeyboardInterrupt:
        print("\n" + "=" * 75)
        print("TRAINING INTERRUPTED")
        print("=" * 75)
        print(
            "Completed epoch checkpoints "
            "have been preserved."
        )
        print(
            "Run the same command again to resume "
            "from the last completed epoch."
        )
        print(
            "An unfinished epoch will be repeated."
        )
        return

    # ========================================================
    # FINAL SUMMARY
    # ========================================================
    elapsed = time.time() - total_start
    print("\n" + "=" * 75)
    print("ALL REQUESTED EXPERIMENTS COMPLETE")
    print("=" * 75)
    for item in completed:
        print(
            f"x{item['timestep']:<4} | "
            f"Completed epochs: "
            f"{item['completed_epochs']}"
        )
    print(
        f"\nTotal runtime: "
        f"{elapsed / 3600:.2f} hours"
    )
    print("=" * 75)

if __name__ == "__main__":
    main()
