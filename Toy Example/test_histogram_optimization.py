import os
import torch
from torchvision.utils import save_image

from train_histoGAN import RGBuvHistogram, histogram_loss

# SETTINGS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N_IMAGES = 16
STEPS = 1000
LR = 0.01
TARGET_INDEX = 2  # High green

OUTPUT_DIR = "histogram_optimization_test"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(42)

# LOAD HISTOGRAM FUNCTION

histogram = RGBuvHistogram().to(DEVICE)

# LOAD TARGET HISTOGRAM

reference_histograms = torch.load(
    "histogan_xt300/reference_histograms.pt",
    map_location=DEVICE,
    weights_only=True
)

target = reference_histograms[
    TARGET_INDEX:TARGET_INDEX + 1
].expand(N_IMAGES, -1, -1, -1)

# INITIALIZE RANDOM IMAGES

x = torch.randn(
    N_IMAGES, 3, 32, 32,
    device=DEVICE
)

x = torch.sigmoid(x)
x = x.detach().requires_grad_(True)

save_image(
    x.detach(),
    f"{OUTPUT_DIR}/initial.png",
    nrow=4
)

# OPTIMIZE PIXELS DIRECTLY

optimizer = torch.optim.Adam([x], lr=LR)

def print_stats(step):

    with torch.no_grad():

        loss = histogram_loss(histogram(x), target)

        r, g, b = (x * 2 - 1).mean(
            dim=(2, 3)
        ).unbind(dim=1)

        gr = g - r
        gb = g - b

        print(
            f"Step {step:4d} | "
            f"Loss: {loss.item():.6f} | "
            f"G-R: {gr.mean().item():.6f} | "
            f"G-B: {gb.mean().item():.6f} | "
            f"Margin: {torch.minimum(gr, gb).mean().item():.6f}"
        )

print_stats(0)

for step in range(1, STEPS + 1):

    optimizer.zero_grad()

    generated_hist = histogram(x)

    loss = histogram_loss(generated_hist, target)

    loss.backward()

    optimizer.step()

    # Keep pixels within [0,1]
    with torch.no_grad():
        x.clamp_(0, 1)

    if step % 100 == 0:

        print_stats(step)

        save_image(
            x.detach(),
            f"{OUTPUT_DIR}/step_{step}.png",
            nrow=4
        )

print("\nTarget reference:")
print("G-R: 0.140184")
print("G-B: 0.175261")

print("\nOptimization complete.")