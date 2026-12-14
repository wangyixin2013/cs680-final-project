import os
import time
import torch
from torchvision.utils import save_image
from diffusers import DDPMPipeline

# IMPORTANT:
# This assumes train_styleGAN.py defines Generator
# and does NOT start training when imported.
from train_styleGAN import Generator


# ============================================================
# SETTINGS
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LATENT_DIM = 100
T_HANDOFF = 300
N_IMAGES = 16
TARGET_MARGIN = 0.30

# CHANGE THIS TO WHICHEVER CHECKPOINT YOU WANT TO TEST
GAN_PATH = "stylegan2_xt_green/generator_epoch_18.pt"
# Example EMA checkpoint:
# GAN_PATH = "stylegan2_xt_green/generator_ema_epoch_8.pt"

OUTPUT_DIR = "test_stylegan_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Device:", DEVICE)
print("Checkpoint:", GAN_PATH)
print("Target margin:", TARGET_MARGIN)


# ============================================================
# LOAD STYLEGAN GENERATOR
# ============================================================

G = Generator(latent_dim=LATENT_DIM).to(DEVICE)

ckpt = torch.load(GAN_PATH, map_location=DEVICE)

# Handle different checkpoint formats
if isinstance(ckpt, dict):
    if "generator" in ckpt:
        ckpt = ckpt["generator"]
    elif "g_ema" in ckpt:
        ckpt = ckpt["g_ema"]
    elif "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]

missing, unexpected = G.load_state_dict(ckpt, strict=False)

if len(missing) > 0:
    print("Missing keys:", missing)

if len(unexpected) > 0:
    print("Unexpected keys:", unexpected)

G.eval()

print("StyleGAN generator loaded.")


# ============================================================
# LOAD PRETRAINED DIFFUSION MODEL
# ============================================================

pipe = DDPMPipeline.from_pretrained("google/ddpm-cifar10-32")
pipe = pipe.to(DEVICE)

unet = pipe.unet
scheduler = pipe.scheduler

unet.eval()

print("Diffusion loaded.")


# ============================================================
# GENERATE x_t FROM STYLEGAN
# ============================================================

print("\nRunning StyleGAN -> diffusion...")

if DEVICE == "cuda":
    torch.cuda.synchronize()
start = time.time()

with torch.no_grad():

    # StyleGAN usually uses z as [B, latent_dim], not [B, latent_dim, 1, 1]
    z = torch.randn(N_IMAGES, LATENT_DIM, device=DEVICE)

    target = torch.full(
        (N_IMAGES,),
        TARGET_MARGIN,
        device=DEVICE
    )

    # If your Generator returns extra outputs, keep only the image
    sample = G(z, target)

    if isinstance(sample, (tuple, list)):
        sample = sample[0]


# ============================================================
# SAVE RAW x_300 OUTPUT
# ============================================================

raw_vis = sample.clamp(-1, 1)
raw_vis = (raw_vis + 1) / 2

raw_path = os.path.join(
    OUTPUT_DIR,
    f"stylegan_x{T_HANDOFF}_margin_{TARGET_MARGIN:.2f}.png"
)

save_image(
    raw_vis,
    raw_path,
    nrow=4
)


# ============================================================
# PRINT RGB BEFORE DIFFUSION
# ============================================================

rgb_before = sample.mean(dim=(0, 2, 3))

r_before = rgb_before[0].item()
g_before = rgb_before[1].item()
b_before = rgb_before[2].item()

print(f"\nAverage RGB at x{T_HANDOFF}:")
print("Red:  ", r_before)
print("Green:", g_before)
print("Blue: ", b_before)
print("G-R:  ", g_before - r_before)
print("G-B:  ", g_before - b_before)


# ============================================================
# DIFFUSION: x_t -> x_0
# ============================================================

scheduler.set_timesteps(1000)

with torch.no_grad():

    for t in range(T_HANDOFF, -1, -1):

        timestep = torch.full(
            (N_IMAGES,),
            t,
            device=DEVICE,
            dtype=torch.long
        )

        noise_pred = unet(sample, timestep).sample

        sample = scheduler.step(
            noise_pred,
            t,
            sample
        ).prev_sample


if DEVICE == "cuda":
    torch.cuda.synchronize()

hybrid_time = time.time() - start

print(f"\nStyleGAN + diffusion time: {hybrid_time:.2f} seconds")


# ============================================================
# PRINT RGB AFTER DIFFUSION
# ============================================================

rgb_after = sample.mean(dim=(0, 2, 3))

r_after = rgb_after[0].item()
g_after = rgb_after[1].item()
b_after = rgb_after[2].item()

print("\nAverage RGB after diffusion:")
print("Red:  ", r_after)
print("Green:", g_after)
print("Blue: ", b_after)
print("G-R:  ", g_after - r_after)
print("G-B:  ", g_after - b_after)


# ============================================================
# SAVE FINAL DIFFUSED RESULT
# ============================================================

final_vis = sample.clamp(-1, 1)
final_vis = (final_vis + 1) / 2

final_path = os.path.join(
    OUTPUT_DIR,
    f"stylegan_plus_diffusion_margin_{TARGET_MARGIN:.2f}.png"
)

save_image(
    final_vis,
    final_path,
    nrow=4
)


# ============================================================
# SUMMARY
# ============================================================

print("\n==============================")
print("RESULTS")
print("==============================")
print(f"Target margin:           {TARGET_MARGIN:.2f}")
print(f"Handoff timestep:        {T_HANDOFF}")
print(f"Total time:              {hybrid_time:.2f} sec")
print("\nSaved:")
print(raw_path)
print(final_path)