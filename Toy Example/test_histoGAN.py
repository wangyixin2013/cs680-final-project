import os
import time
import torch

from torchvision.utils import save_image
from diffusers import DDPMPipeline

from train_histoGAN import (
    Generator,
    RGBuvHistogram,
    histogram_loss
)


# ============================================================
# SETTINGS
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LATENT_DIM = 100
T_HANDOFF = 300
N_IMAGES = 16
SEED = 42

EPOCH = 11
USE_EMA = False

# 0 = low green
# 1 = medium green
# 2 = high green

TARGET_INDEX = 2

TRAIN_DIR = "histogan_xt300"
OUTPUT_DIR = "test_histogan_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

prefix = "generator_ema" if USE_EMA else "generator"

GAN_PATH = os.path.join(
    TRAIN_DIR,
    f"{prefix}_epoch_{EPOCH}.pt"
)

HIST_PATH = os.path.join(
    TRAIN_DIR,
    "reference_histograms.pt"
)

TARGET_NAME = [
    "low_green",
    "medium_green",
    "high_green"
][TARGET_INDEX]

NAME = f"epoch_{EPOCH}_{prefix}_{TARGET_NAME}"

torch.manual_seed(SEED)

print("Device:", DEVICE)
print("Checkpoint:", GAN_PATH)
print("Target:", TARGET_NAME)


# ============================================================
# LOAD HISTOGAN
# ============================================================

G = Generator().to(DEVICE)

G.load_state_dict(
    torch.load(
        GAN_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

G.eval()

histogram = RGBuvHistogram().to(DEVICE)

print("HistoGAN loaded.")


# ============================================================
# LOAD TARGET HISTOGRAM
# ============================================================

reference_histograms = torch.load(
    HIST_PATH,
    map_location=DEVICE,
    weights_only=True
)

target_hist = reference_histograms[
    TARGET_INDEX:TARGET_INDEX + 1
].expand(N_IMAGES, -1, -1, -1)

print("Target histogram shape:", target_hist.shape)


# ============================================================
# LOAD DIFFUSION
# ============================================================

pipe = DDPMPipeline.from_pretrained(
    "google/ddpm-cifar10-32"
).to(DEVICE)

unet = pipe.unet
scheduler = pipe.scheduler

unet.eval()

scheduler.set_timesteps(1000)

print("Diffusion loaded.")


# ============================================================
# RGB DIAGNOSTICS
# ============================================================

def print_rgb(sample, title):

    r, g, b = sample.mean(
        dim=(2, 3)
    ).unbind(dim=1)

    gr = g - r
    gb = g - b

    margin = torch.minimum(gr, gb)

    print(f"\n{title}")
    print(f"Red:          {r.mean().item():.6f}")
    print(f"Green:        {g.mean().item():.6f}")
    print(f"Blue:         {b.mean().item():.6f}")
    print(f"G-R:          {gr.mean().item():.6f}")
    print(f"G-B:          {gb.mean().item():.6f}")
    print(f"Green margin: {margin.mean().item():.6f}")

    print(
        f"Green images: "
        f"{(margin > 0).sum().item()}/{len(margin)}"
    )

    print(f"Std:          {sample.std().item():.6f}")


# ============================================================
# HISTOGAN GENERATES x300
# ============================================================

if DEVICE == "cuda":
    torch.cuda.synchronize()

start = time.time()

with torch.no_grad():

    z = torch.randn(
        N_IMAGES,
        LATENT_DIM,
        device=DEVICE
    )

    generated = G(
        z,
        target_hist,
        noise_mode="const"
    )

    generated_hist = histogram(generated)

    hist_error = histogram_loss(
        generated_hist,
        target_hist
    ).item()


# ============================================================
# SAVE RAW HISTOGAN OUTPUT
# ============================================================

raw_path = os.path.join(
    OUTPUT_DIR,
    f"{NAME}_x300.png"
)

save_image(
    generated,
    raw_path,
    nrow=4
)

print("\nHistogram loss:", hist_error)


# ============================================================
# CONVERT [0,1] BACK TO [-1,1]
# ============================================================

sample = generated * 2 - 1

print_rgb(sample, "RGB before diffusion")


# ============================================================
# DIFFUSION: x300 -> x0
# ============================================================

print("\nRunning reverse diffusion...")

rng = torch.Generator(
    device=DEVICE
).manual_seed(SEED)

with torch.no_grad():

    for t in range(T_HANDOFF, -1, -1):

        timestep = torch.full(
            (N_IMAGES,),
            t,
            device=DEVICE,
            dtype=torch.long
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

        if t % 50 == 0:
            print("Timestep:", t)


if DEVICE == "cuda":
    torch.cuda.synchronize()

total_time = time.time() - start


# ============================================================
# FINAL RGB
# ============================================================

print_rgb(sample, "RGB after diffusion")


# ============================================================
# SAVE FINAL IMAGE
# ============================================================

final_image = (
    sample.clamp(-1, 1) + 1
) / 2

final_path = os.path.join(
    OUTPUT_DIR,
    f"{NAME}_diffusion.png"
)

save_image(
    final_image,
    final_path,
    nrow=4
)


# ============================================================
# SUMMARY
# ============================================================

print("\n==============================")
print("RESULTS")
print("==============================")

print("Epoch:", EPOCH)
print("EMA:", USE_EMA)
print("Target:", TARGET_NAME)
print(f"Histogram loss: {hist_error:.6f}")
print(f"Total time: {total_time:.2f} seconds")

print("\nSaved:")
print(raw_path)
print(final_path)