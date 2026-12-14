import os
import math
import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from diffusers import DDPMScheduler

from train_styleGAN import (
    EqualLinear,
    StyleConv,
    StyleBlock,
    ToRGB,
    Discriminator,
    activate
)


# ============================================================
# SETTINGS
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 32
EPOCHS = 20
LR = 2e-4

LATENT_DIM = 100
STYLE_DIM = 128

T_HANDOFF = 300

HIST_BINS = 64
HIST_SIGMA = 0.02
LAMBDA_HIST = 2.0

R1_GAMMA = 0.01
R1_INTERVAL = 16

EMA_KIMG = 10.0

SEED = 42
RESUME = False

N_IMAGES = 16

OUTPUT_DIR = "histogan_xt300"

EPS = 1e-6


# ============================================================
# DIFFERENTIABLE RGB-UV HISTOGRAM
# ============================================================

class RGBuvHistogram(nn.Module):

    def __init__(self, bins=HIST_BINS, sigma=HIST_SIGMA):
        super().__init__()

        self.bins = bins
        self.sigma = sigma

        self.register_buffer(
            "centers",
            torch.linspace(-3.0, 3.0, bins)
        )

    def kernel(self, values):

        distance = (
            values.unsqueeze(-1) - self.centers
        ) / self.sigma

        return 1.0 / (1.0 + distance.square())

    def forward(self, x):

        # HistoGAN histogram boundary
        x = x.float().clamp(0, 1)

        # [B, 3, H*W]
        pixels = x.flatten(2)

        r, g, b = pixels.unbind(dim=1)

        intensity = torch.sqrt(
            r.square() +
            g.square() +
            b.square() +
            EPS
        )

        log_r = torch.log(r + EPS)
        log_g = torch.log(g + EPS)
        log_b = torch.log(b + EPS)

        # Three RGB-uv histogram channels

        ratios = [

            (log_r - log_g, log_r - log_b),

            (log_g - log_r, log_g - log_b),

            (log_b - log_r, log_b - log_g)
        ]

        histograms = []

        for u, v in ratios:

            ku = self.kernel(u)
            kv = self.kernel(v)

            weighted_ku = (
                ku * intensity.unsqueeze(-1)
            )

            hist = torch.bmm(
                weighted_ku.transpose(1, 2),
                kv
            )

            histograms.append(hist)

        hist = torch.stack(histograms, dim=1)

        # Normalize the entire histogram

        hist = hist / (
            hist.sum(dim=(1, 2, 3), keepdim=True) + EPS
        )

        return hist


# ============================================================
# HELLINGER HISTOGRAM LOSS
# ============================================================

def histogram_loss(generated_hist, target_hist):

    difference = (
        torch.sqrt(generated_hist + EPS)
        - torch.sqrt(target_hist + EPS)
    )

    distance = torch.linalg.vector_norm(
        difference.flatten(1),
        dim=1
    ) / math.sqrt(2.0)

    return distance.mean()


# ============================================================
# TARGET HISTOGRAM INTERPOLATION
# ============================================================

@torch.no_grad()
def sample_target_histograms(real_hist):

    n = real_hist.shape[0]

    idx1 = torch.randint(n, (n,), device=real_hist.device)
    idx2 = torch.randint(n, (n,), device=real_hist.device)

    h1 = real_hist[idx1]
    h2 = real_hist[idx2]

    ratio = torch.rand(
        n, 1, 1, 1,
        device=real_hist.device
    )

    target = ratio * h1 + (1.0 - ratio) * h2

    return target


# ============================================================
# HISTOGAN GENERATOR
# ============================================================

class Generator(nn.Module):

    def __init__(
        self,
        latent_dim=LATENT_DIM,
        style_dim=STYLE_DIM,
        hist_bins=HIST_BINS
    ):
        super().__init__()

        # Random latent mapping network

        self.mapping = nn.ModuleList([

            EqualLinear(latent_dim, style_dim, lr_mul=0.01),

            EqualLinear(style_dim, style_dim, lr_mul=0.01),

            EqualLinear(style_dim, style_dim, lr_mul=0.01),

            EqualLinear(style_dim, style_dim, lr_mul=0.01)
        ])

        # Histogram projection network

        hist_dim = 3 * hist_bins * hist_bins

        self.hist_projection = nn.ModuleList([

            EqualLinear(hist_dim, 256),

            EqualLinear(256, style_dim)
        ])

        # Learned constant

        self.constant = nn.Parameter(
            torch.randn(1, 256, 4, 4)
        )

        # ==================================================
        # FIRST TWO BLOCKS:
        # Random latent controls image structure
        # ==================================================

        self.first = StyleConv(
            256, 256, style_dim, 4
        )

        self.first_rgb = ToRGB(
            256, style_dim
        )

        self.block8 = StyleBlock(
            256, 256, style_dim, 8
        )

        # ==================================================
        # LAST TWO BLOCKS:
        # Target histogram controls color
        # ==================================================

        self.block16 = StyleBlock(
            256, 128, style_dim, 16
        )

        self.block32 = StyleBlock(
            128, 64, style_dim, 32
        )

    def forward(self, z, target_hist, noise_mode=None):

        if noise_mode is None:
            noise_mode = "random" if self.training else "const"

        batch_size = z.shape[0]

        z = z.reshape(batch_size, -1)

        # Normalize latent noise

        z = z * torch.rsqrt(
            z.square().mean(dim=1, keepdim=True) + EPS
        )

        # Random latent mapping

        w = z

        for layer in self.mapping:
            w = activate(layer(w))

        # Histogram mapping
        # Square-root representation improves scaling
        # for sparse normalized histograms.

        h = torch.sqrt(target_hist.clamp_min(0) + EPS)
        h = h.reshape(batch_size, -1)

        h = h * torch.rsqrt(
            h.square().mean(dim=1, keepdim=True) + EPS
        )

        for layer in self.hist_projection:
            h = activate(layer(h))

        # Styles for synthesis blocks

        ws = w.unsqueeze(1).repeat(1, 3, 1)
        hs = h.unsqueeze(1).repeat(1, 3, 1)

        # Start from learned constant

        x = self.constant.expand(
            batch_size, -1, -1, -1
        )

        # 4 x 4: random latent

        x = self.first(x, w, noise_mode)
        rgb = self.first_rgb(x, w)

        # 8 x 8: random latent

        x, rgb = self.block8(
            x, rgb, ws, noise_mode
        )

        # 16 x 16: histogram conditioning

        x, rgb = self.block16(
            x, rgb, hs, noise_mode
        )

        # 32 x 32: histogram conditioning

        x, rgb = self.block32(
            x, rgb, hs, noise_mode
        )

        # Bound generated images to [0,1]

        return torch.sigmoid(rgb)


# ============================================================
# CREATE BOUNDED REAL x300
# ============================================================

def create_real_xt(clean, scheduler, noise=None):

    n = clean.shape[0]

    if noise is None:
        noise = torch.randn_like(clean)

    t = torch.full(
        (n,),
        T_HANDOFF,
        dtype=torch.long,
        device=clean.device
    )

    real_xt = scheduler.add_noise(
        clean, noise, t
    )

    # Convert noisy data to [0,1]
    # Clip the resulting image, not the Gaussian noise

    real_xt = ((real_xt + 1.0) / 2.0).clamp(0, 1)

    return real_xt


# ============================================================
# RGB DIAGNOSTICS
# ============================================================

def channel_diffs(x):

    # Convert back to our previous [-1,1] representation
    # so margins remain comparable with previous experiments.

    x = x * 2.0 - 1.0

    r, g, b = x.mean(dim=(2, 3)).unbind(dim=1)

    return g - r, g - b


# ============================================================
# EMA
# ============================================================

@torch.no_grad()
def update_ema(ema, model, n):

    beta = 0.5 ** (
        n / (EMA_KIMG * 1000)
    )

    for p_ema, p in zip(
        ema.parameters(), model.parameters()
    ):
        p_ema.lerp_(p, 1.0 - beta)

    for b_ema, b in zip(
        ema.buffers(), model.buffers()
    ):
        b_ema.copy_(b)


# ============================================================
# FIXED REFERENCE IMAGES FOR COLOR EVALUATION
# ============================================================

@torch.no_grad()
def create_reference_images(dataset, scheduler):

    rng = torch.Generator(device=DEVICE)
    rng.manual_seed(123)

    clean = torch.stack([
        dataset[i][0] for i in range(512)
    ]).to(DEVICE)

    noise = torch.randn(
        clean.shape,
        device=DEVICE,
        generator=rng
    )

    real = create_real_xt(
        clean, scheduler, noise
    )

    gr, gb = channel_diffs(real)

    margins = torch.minimum(gr, gb)

    order = torch.argsort(margins)

    # Select three real reference images:
    # relatively non-green, moderate, and highly green.

    indices = [
        order[len(order) // 4],
        order[len(order) * 3 // 4],
        order[-1]
    ]

    references = torch.stack([
        real[i] for i in indices
    ])

    return references


# ============================================================
# EVALUATE GENERATORS
# ============================================================

@torch.no_grad()
def evaluate(G, G_ema, histogram, fixed_z, references, epoch):

    G.eval()
    G_ema.eval()

    reference_hist = histogram(references)

    names = ["low_green", "medium_green", "high_green"]

    for i, name in enumerate(names):

        target_hist = reference_hist[i:i + 1].expand(
            fixed_z.shape[0], -1, -1, -1
        )

        target_gr, target_gb = channel_diffs(
            references[i:i + 1]
        )

        print(f"\nTarget histogram: {name}")

        print(
            f"Reference | "
            f"G-R: {target_gr.mean():.6f} | "
            f"G-B: {target_gb.mean():.6f}"
        )

        for model_name, model, prefix in [

            ("Original", G, "histogan"),

            ("EMA", G_ema, "histogan_ema")
        ]:

            fake = model(
                fixed_z,
                target_hist,
                noise_mode="const"
            )

            fake_hist = histogram(fake)

            hist_error = histogram_loss(
                fake_hist, target_hist
            )

            gr, gb = channel_diffs(fake)

            print(
                f"{model_name:8s} | "
                f"G-R: {gr.mean():.6f} | "
                f"G-B: {gb.mean():.6f} | "
                f"Histogram loss: {hist_error.item():.6f}"
            )

            print(
                f"  Per-image min mean: "
                f"{torch.minimum(gr, gb).mean():.4f} | "
                f"Std: {(fake * 2 - 1).std():.4f}"
            )

            save_image(
                fake,
                os.path.join(
                    OUTPUT_DIR,
                    f"{prefix}_epoch_{epoch}_{name}.png"
                ),
                nrow=4
            )

    G.train()


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def main():

    torch.manual_seed(SEED)

    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    checkpoint_path = os.path.join(
        OUTPUT_DIR,
        "latest_checkpoint.pt"
    )

    if os.path.exists(checkpoint_path) and not RESUME:

        raise RuntimeError(
            "Existing checkpoint found. "
            "Set RESUME=True or change OUTPUT_DIR."
        )

    print("Device:", DEVICE)

    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))


    # ========================================================
    # LOAD CIFAR-10
    # ========================================================

    transform = transforms.Compose([

        transforms.ToTensor(),

        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])

    dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE == "cuda")
    )


    # ========================================================
    # LOAD DIFFUSION SCHEDULER
    # ========================================================

    scheduler = DDPMScheduler.from_pretrained(
        "google/ddpm-cifar10-32"
    )


    # ========================================================
    # INITIALIZE HISTOGAN
    # ========================================================

    G = Generator().to(DEVICE)

    D = Discriminator().to(DEVICE)

    histogram = RGBuvHistogram().to(DEVICE)

    G_ema = copy.deepcopy(G)

    G_ema.eval()
    G_ema.requires_grad_(False)


    # ========================================================
    # OPTIMIZERS
    # ========================================================

    opt_G = torch.optim.Adam(
        G.parameters(),
        lr=LR,
        betas=(0.0, 0.99)
    )

    opt_D = torch.optim.Adam(
        D.parameters(),
        lr=LR,
        betas=(0.0, 0.99)
    )


    # ========================================================
    # FIXED EVALUATION INPUTS
    # ========================================================

    fixed_z = torch.randn(
        N_IMAGES,
        LATENT_DIM,
        generator=torch.Generator().manual_seed(123)
    ).to(DEVICE)

    references = create_reference_images(
        dataset, scheduler
    )

    start_epoch = 0
    step = 0


    # ========================================================
    # RESUME TRAINING
    # ========================================================

    if RESUME:

        ckpt = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        G_ema.load_state_dict(ckpt["G_ema"])

        opt_G.load_state_dict(ckpt["opt_G"])
        opt_D.load_state_dict(ckpt["opt_D"])

        start_epoch = ckpt["epoch"]
        step = ckpt["step"]

        fixed_z = ckpt["fixed_z"].to(DEVICE)
        references = ckpt["references"].to(DEVICE)

        torch.set_rng_state(ckpt["rng_cpu"])

        if DEVICE == "cuda" and ckpt["rng_cuda"] is not None:

            torch.cuda.set_rng_state_all(
                ckpt["rng_cuda"]
            )

        print("Resuming after epoch", start_epoch)


    # Save reference images and target histograms

    save_image(
        references,
        os.path.join(OUTPUT_DIR, "reference_colors.png"),
        nrow=3
    )

    torch.save(
        histogram(references).detach().cpu(),
        os.path.join(OUTPUT_DIR, "reference_histograms.pt")
    )

    print("CIFAR images:", len(dataset))
    print("Batches:", len(loader))

    print(
        "Generator parameters:",
        sum(p.numel() for p in G.parameters())
    )

    print(
        "Discriminator parameters:",
        sum(p.numel() for p in D.parameters())
    )


    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(start_epoch + 1, EPOCHS + 1):

        start = time.time()

        totals = torch.zeros(4, device=DEVICE)
        seen = 0

        G.train()
        D.train()

        for batch_idx, (clean, _) in enumerate(loader):

            step += 1

            clean = clean.to(
                DEVICE, non_blocking=True
            )

            n = clean.shape[0]


            # ================================================
            # GENERATE REAL BOUNDED x300
            # ================================================

            real = create_real_xt(clean, scheduler)

            with torch.no_grad():

                real_hist = histogram(real)

                target_hist = sample_target_histograms(
                    real_hist
                )


            # ================================================
            # TRAIN DISCRIMINATOR
            # ================================================

            D.requires_grad_(True)

            opt_D.zero_grad(set_to_none=True)

            z = torch.randn(
                n, LATENT_DIM, device=DEVICE
            )

            with torch.no_grad():

                fake = G(z, target_hist)

            real_score = D(real)
            fake_score = D(fake)

            loss_D = (

                F.softplus(-real_score).mean()

                + F.softplus(fake_score).mean()
            )

            loss_D.backward()


            # ================================================
            # R1 REGULARIZATION
            # ================================================

            if step % R1_INTERVAL == 0 and R1_GAMMA > 0:

                r = real[:min(16, n)]

                r = r.detach().requires_grad_(True)

                grad = torch.autograd.grad(
                    D(r).sum(),
                    r,
                    create_graph=True
                )[0]

                r1 = grad.square().flatten(1).sum(1).mean()

                penalty = (
                    0.5 * R1_GAMMA * R1_INTERVAL * r1
                )

                penalty.backward()

            opt_D.step()


            # ================================================
            # TRAIN GENERATOR
            # ================================================

            D.requires_grad_(False)

            opt_G.zero_grad(set_to_none=True)

            z = torch.randn(
                n, LATENT_DIM, device=DEVICE
            )

            target_hist = sample_target_histograms(
                real_hist
            )

            fake = G(z, target_hist)

            # Adversarial realism loss

            realism = F.softplus(
                -D(fake)
            ).mean()

            # Differentiable color histogram

            fake_hist = histogram(fake)

            # Hellinger histogram loss

            hist_loss = histogram_loss(
                fake_hist,
                target_hist
            )

            # Total generator loss

            loss_G = (
                realism + LAMBDA_HIST * hist_loss
            )

            loss_G.backward()

            opt_G.step()

            D.requires_grad_(True)


            # ================================================
            # EMA UPDATE
            # ================================================

            update_ema(G_ema, G, n)


            # ================================================
            # RECORD LOSSES
            # ================================================

            values = torch.stack([

                loss_D.detach(),

                realism.detach(),

                hist_loss.detach(),

                loss_G.detach()
            ])

            totals += n * values
            seen += n

            if batch_idx % 100 == 0:

                d, r, h, total = values.tolist()

                print(
                    f"Epoch {epoch}/{EPOCHS} | "
                    f"Batch {batch_idx}/{len(loader)} | "
                    f"D: {d:.4f} | "
                    f"Realism: {r:.4f} | "
                    f"Histogram: {h:.4f} | "
                    f"G Total: {total:.4f}",
                    flush=True
                )


        # ====================================================
        # EVALUATE AFTER EVERY EPOCH
        # ====================================================

        evaluate(
            G,
            G_ema,
            histogram,
            fixed_z,
            references,
            epoch
        )

        d, r, h, total = (
            totals / seen
        ).tolist()

        print(
            f"\nEpoch {epoch} averages | "
            f"D: {d:.4f} | "
            f"Realism: {r:.4f} | "
            f"Histogram: {h:.4f} | "
            f"G Total: {total:.4f}"
        )

        print(
            f"Epoch time: {time.time() - start:.1f} seconds",
            flush=True
        )


        # ====================================================
        # SAVE ALL MODEL CHECKPOINTS
        # ====================================================

        for name, model in [

            ("generator", G),

            ("generator_ema", G_ema),

            ("discriminator", D)
        ]:

            torch.save(
                model.state_dict(),
                os.path.join(
                    OUTPUT_DIR,
                    f"{name}_epoch_{epoch}.pt"
                )
            )


        # ====================================================
        # SAVE FULL TRAINING STATE
        # ====================================================

        ckpt = dict(

            epoch=epoch,
            step=step,

            G=G.state_dict(),
            D=D.state_dict(),
            G_ema=G_ema.state_dict(),

            opt_G=opt_G.state_dict(),
            opt_D=opt_D.state_dict(),

            fixed_z=fixed_z,
            references=references,

            rng_cpu=torch.get_rng_state(),

            rng_cuda=(
                torch.cuda.get_rng_state_all()
                if DEVICE == "cuda"
                else None
            )
        )

        torch.save(
            ckpt,
            checkpoint_path + ".tmp"
        )

        os.replace(
            checkpoint_path + ".tmp",
            checkpoint_path
        )

    print("HistoGAN training complete.")


if __name__ == "__main__":
    main()