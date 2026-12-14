import sys
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from torchvision.datasets import CIFAR10
from torchvision.utils import save_image
from diffusers import DDPMScheduler


# ============================================================
# IMPORT THE ORIGINAL HISTOGAN
# ============================================================

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "HistoGAN_original"

sys.path.insert(0, str(REPO))

from histoGAN import Trainer


# ============================================================
# SETTINGS
# ============================================================

DEVICE = "cuda"

IMAGE_SIZE = 32
LATENT_DIM = 512
STYLE_DEPTH = 8
NETWORK_CAPACITY = 16

BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 8

EPOCHS = 20
LR = 2e-4

T_HANDOFF = 300

HIST_BINS = 64
HIST_SIGMA = 0.02
LAMBDA_HIST = 2.0

SEED = 42
RESUME = False

OUTPUT_DIR = ROOT / "histogan_original_xt300"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT = OUTPUT_DIR / "latest_checkpoint.pt"


# ============================================================
# MAIN
# ============================================================

def main():

    assert torch.cuda.is_available(), "CUDA required"

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    print("Device:", torch.cuda.get_device_name(0))

    if CHECKPOINT.exists() and not RESUME:
        raise RuntimeError(
            "Checkpoint already exists. Set RESUME=True."
        )


    # ========================================================
    # LOAD CIFAR-10
    # ========================================================

    dataset = CIFAR10(
        root=str(ROOT / "data"),
        train=True,
        download=True
    )

    # Store original CIFAR-10 images in CPU memory

    clean_images = torch.from_numpy(
        dataset.data
    ).permute(0, 3, 1, 2)

    n_samples = len(clean_images)

    print("Training images:", n_samples)


    # ========================================================
    # LOAD DIFFUSION SCHEDULER
    # ========================================================

    scheduler = DDPMScheduler.from_pretrained(
        "google/ddpm-cifar10-32"
    )


    # ========================================================
    # CREATE NOISY CIFAR-10 IMAGES
    # ========================================================

    @torch.no_grad()
    def noisy_images(indices, generator=None):

        x = clean_images[indices].to(
            DEVICE, dtype=torch.float32
        )

        # Original DDPM normalization

        x = x / 127.5 - 1.0

        noise = torch.randn(
            x.shape,
            device=DEVICE,
            generator=generator
        )

        t = torch.full(
            (x.shape[0],),
            T_HANDOFF,
            dtype=torch.long,
            device=DEVICE
        )

        xt = scheduler.add_noise(x, noise, t)

        # Convert to HistoGAN's training range

        xt = ((xt + 1.0) / 2.0).clamp(0, 1)

        return xt


    # ========================================================
    # ORIGINAL HISTOGAN TRAINER
    # ========================================================

    steps_per_epoch = math.ceil(
        n_samples /
        (BATCH_SIZE * GRADIENT_ACCUMULATION)
    )

    trainer = Trainer(

        name="cifar10_xt300",

        results_dir=str(OUTPUT_DIR / "results"),

        models_dir=str(OUTPUT_DIR / "models"),

        image_size=IMAGE_SIZE,

        network_capacity=NETWORK_CAPACITY,

        latent_dim=LATENT_DIM,

        style_depth=STYLE_DEPTH,

        batch_size=BATCH_SIZE,

        gradient_accumulate_every=GRADIENT_ACCUMULATION,

        lr=LR,

        mixed_prob=0.9,

        save_every=steps_per_epoch,

        trunc_psi=0.75,

        hist_bin=HIST_BINS,

        hist_sigma=HIST_SIGMA,

        hist_method="inverse-quadratic",

        hist_resizing="sampling",

        hist_insz=150,

        fp16=False,

        aug_prob=0.0,

        dataset_aug_prob=0.0,

        num_workers=0
    )

    trainer.init_GAN()

    # Use the AUTHORS' original histogram implementation

    histogram = trainer.histBlock


    # ========================================================
    # TRAINING DATA STREAM
    # ========================================================

    def training_stream():

        while True:

            order = torch.randperm(n_samples)

            for indices in order.split(BATCH_SIZE):

                if len(indices) != BATCH_SIZE:
                    continue

                with torch.no_grad():

                    # Real noisy images for discriminator

                    real = noisy_images(indices)

                    # Select two random reference images
                    # for every target histogram

                    idx1 = torch.randint(
                        n_samples, (BATCH_SIZE,)
                    )

                    idx2 = torch.randint(
                        n_samples, (BATCH_SIZE,)
                    )

                    ref1 = noisy_images(idx1)
                    ref2 = noisy_images(idx2)

                    h1 = histogram(ref1)
                    h2 = histogram(ref2)

                    alpha = torch.rand(
                        BATCH_SIZE, 1, 1, 1,
                        device=DEVICE
                    )

                    target_hist = (
                        alpha * h1 +
                        (1.0 - alpha) * h2
                    )

                yield {
                    "images": real,
                    "histograms": target_hist
                }

    trainer.loader = training_stream()


    # ========================================================
    # FIXED REFERENCE HISTOGRAMS FOR EVALUATION
    # ========================================================

    with torch.no_grad():

        rng = torch.Generator(
            device=DEVICE
        ).manual_seed(123)

        references = noisy_images(
            torch.arange(512),
            generator=rng
        )

        rgb = (references * 2 - 1).mean(
            dim=(2, 3)
        )

        gr = rgb[:, 1] - rgb[:, 0]
        gb = rgb[:, 1] - rgb[:, 2]

        margin = torch.minimum(gr, gb)

        order = torch.argsort(margin)

        # Original trainer evaluates four reference histograms

        selected = torch.stack([

            order[128],     # Low green

            order[384],     # Medium green

            order[-1],      # High green

            order[256]      # Median green
        ])

        reference_images = references[selected]

        reference_histograms = histogram(
            reference_images
        )

    save_image(
        reference_images,
        str(OUTPUT_DIR / "reference_images.png"),
        nrow=4
    )

    torch.save(
        reference_histograms.cpu(),
        OUTPUT_DIR / "reference_histograms.pt"
    )

    print("\nReference colors:")

    for i, name in enumerate([
        "Low green",
        "Medium green",
        "High green",
        "Median green"
    ]):

        r, g, b = (
            reference_images[i] * 2 - 1
        ).mean(dim=(1, 2))

        print(
            f"{name}: "
            f"G-R={g-r:.6f}, "
            f"G-B={g-b:.6f}"
        )


    def evaluation_stream():

        while True:

            yield {
                "histograms": reference_histograms
            }

    trainer.loader_evaluate = evaluation_stream()


    # ========================================================
    # RESUME TRAINING
    # ========================================================

    start_epoch = 0

    if RESUME:

        ckpt = torch.load(
            CHECKPOINT,
            map_location="cpu",
            weights_only=True
        )

        trainer.GAN.load_state_dict(
            ckpt["GAN"]
        )

        trainer.GAN.G_opt.load_state_dict(
            ckpt["G_opt"]
        )

        trainer.GAN.D_opt.load_state_dict(
            ckpt["D_opt"]
        )

        trainer.steps = ckpt["steps"]
        trainer.pl_mean = ckpt["pl_mean"]

        start_epoch = ckpt["epoch"]

        print("Resuming after epoch:", start_epoch)


    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    print(
        "\nGenerator parameters:",
        sum(
            p.numel()
            for p in trainer.GAN.G.parameters()
        )
    )

    print(
        "Discriminator parameters:",
        sum(
            p.numel()
            for p in trainer.GAN.D.parameters()
        )
    )

    print(
        "Histogram mapping parameters:",
        sum(
            p.numel()
            for p in trainer.GAN.H.parameters()
        )
    )

    print("Effective batch size:",
          BATCH_SIZE * GRADIENT_ACCUMULATION)

    print("Steps per epoch:", steps_per_epoch)

    print("Total training steps:",
          EPOCHS * steps_per_epoch)


    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(start_epoch + 1, EPOCHS + 1):

        start = time.time()

        total_d = 0.0
        total_g = 0.0
        total_h = 0.0

        for batch in range(steps_per_epoch):

            # IMPORTANT:
            # This is the AUTHORS' ORIGINAL training function.
            #
            # Original generator
            # Original discriminator
            # Original adversarial loss
            # Original histogram loss
            # Original gradient penalty
            # Original path length penalty
            # Original DiffGrad optimizer
            # Original EMA

            trainer.train(alpha=LAMBDA_HIST)

            total_d += trainer.d_loss
            total_g += trainer.g_loss
            total_h += trainer.h_loss

            if batch % 100 == 0:

                print(
                    f"Epoch {epoch}/{EPOCHS} | "
                    f"Batch {batch}/{steps_per_epoch} | "
                    f"D: {trainer.d_loss:.4f} | "
                    f"Realism: {trainer.g_loss:.4f} | "
                    f"Histogram: {trainer.h_loss:.4f} | "
                    f"GP: {trainer.last_gp_loss:.4f}",
                    flush=True
                )


        # ====================================================
        # EPOCH SUMMARY
        # ====================================================

        print(
            f"\nEpoch {epoch} averages | "
            f"D: {total_d / steps_per_epoch:.4f} | "
            f"Realism: {total_g / steps_per_epoch:.4f} | "
            f"Histogram: {total_h / steps_per_epoch:.4f}"
        )

        print(
            f"Epoch time: {time.time() - start:.1f} seconds"
        )


        # ====================================================
        # EVALUATE ORIGINAL AND EMA GENERATORS
        # ====================================================

        trainer.GAN.eval()

        with torch.no_grad():

            rng = torch.Generator(
                device=DEVICE
            ).manual_seed(123)

            z = torch.randn(
                16, LATENT_DIM,
                device=DEVICE,
                generator=rng
            )

            image_noise = torch.rand(
                16, IMAGE_SIZE, IMAGE_SIZE, 1,
                device=DEVICE,
                generator=rng
            )

            for label, S, H, G in [

                (
                    "original",
                    trainer.GAN.S,
                    trainer.GAN.H,
                    trainer.GAN.G
                ),

                (
                    "ema",
                    trainer.GAN.SE,
                    trainer.GAN.HE,
                    trainer.GAN.GE
                )
            ]:

                for target_idx, target_name in enumerate([
                    "low_green",
                    "medium_green",
                    "high_green"
                ]):

                    target = reference_histograms[
                        target_idx:target_idx + 1
                    ].expand(16, -1, -1, -1)

                    outputs = []

                    # Generate in small chunks to save VRAM

                    for i in range(0, 16, BATCH_SIZE):

                        z_batch = z[i:i + BATCH_SIZE]

                        h_batch = target[i:i + BATCH_SIZE]

                        n_batch = image_noise[
                            i:i + BATCH_SIZE
                        ]

                        w = S(z_batch)

                        w = w.unsqueeze(1).repeat(
                            1, G.num_layers - 2, 1
                        )

                        h = H(h_batch)

                        h = h.unsqueeze(1).repeat(
                            1, 2, 1
                        )

                        fake = G(w, h, n_batch)

                        outputs.append(fake)

                    fake = torch.cat(outputs, dim=0)

                    # Original HistoGAN clamps at inference

                    fake = fake.clamp(0, 1)

                    fake_hist = histogram(fake)

                    # Per-image Hellinger diagnostic
                    # Separate from original training loss

                    hist_error = (
                        (
                            fake_hist.sqrt()
                            - target.sqrt()
                        ).flatten(1).norm(dim=1)
                        / math.sqrt(2.0)
                    ).mean()

                    rgb = (
                        fake * 2 - 1
                    ).mean(dim=(2, 3))

                    gr = rgb[:, 1] - rgb[:, 0]
                    gb = rgb[:, 1] - rgb[:, 2]

                    print(
                        f"{label} | {target_name} | "
                        f"G-R: {gr.mean():.6f} | "
                        f"G-B: {gb.mean():.6f} | "
                        f"Margin: "
                        f"{torch.minimum(gr, gb).mean():.6f} | "
                        f"Histogram error: {hist_error:.6f}"
                    )

                    save_image(
                        fake,
                        str(
                            OUTPUT_DIR /
                            f"{label}_epoch_{epoch}_"
                            f"{target_name}.png"
                        ),
                        nrow=4
                    )


        # ====================================================
        # SAVE GENERATOR + BOTH MAPPING NETWORKS
        # ====================================================

        torch.save({

            "G": trainer.GAN.G.state_dict(),

            "S": trainer.GAN.S.state_dict(),

            "H": trainer.GAN.H.state_dict()

        }, OUTPUT_DIR / f"generator_epoch_{epoch}.pt")


        torch.save({

            "G": trainer.GAN.GE.state_dict(),

            "S": trainer.GAN.SE.state_dict(),

            "H": trainer.GAN.HE.state_dict()

        }, OUTPUT_DIR / f"generator_ema_epoch_{epoch}.pt")


        torch.save(

            trainer.GAN.D.state_dict(),

            OUTPUT_DIR / f"discriminator_epoch_{epoch}.pt"
        )


        # ====================================================
        # SAVE FULL TRAINING CHECKPOINT
        # ====================================================

        state = {

            "epoch": epoch,

            "steps": trainer.steps,

            "pl_mean": float(trainer.pl_mean),

            "GAN": trainer.GAN.state_dict(),

            "G_opt": trainer.GAN.G_opt.state_dict(),

            "D_opt": trainer.GAN.D_opt.state_dict()
        }

        temporary = CHECKPOINT.with_suffix(".tmp")

        torch.save(state, temporary)

        temporary.replace(CHECKPOINT)

        print("Checkpoint saved.", flush=True)

    print("\nTraining complete.")


if __name__ == "__main__":

    main()