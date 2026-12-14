import sys
import math
import torch
from pathlib import Path
from torchvision.utils import save_image

sys.path.insert(0, str(Path("HistoGAN_original").resolve()))

from histoGAN.histoGAN import (
    Generator,
    StyleVectorizer,
    HistVectorizer
)

from histogram_classes.RGBuvHistBlock import RGBuvHistBlock

# SETTINGS

DEVICE = "cuda"
EPOCH = 5
STEPS = 500
LR = 0.01

torch.manual_seed(42)

# LOAD ORIGINAL HISTOGAN

G = Generator(32, 512, 16).to(DEVICE)
S = StyleVectorizer(512, 8).to(DEVICE)
H = HistVectorizer(64, 512, 8).to(DEVICE)

checkpoint = torch.load(
    f"histogan_original_xt300/generator_epoch_{EPOCH}.pt",
    map_location=DEVICE,
    weights_only=True
)

G.load_state_dict(checkpoint["G"])
S.load_state_dict(checkpoint["S"])
H.load_state_dict(checkpoint["H"])

# Freeze all networks

for model in [G, S, H]:
    model.eval()
    model.requires_grad_(False)

# HISTOGRAM FUNCTION

histogram = RGBuvHistBlock(
    h=64,
    insz=150,
    resizing="sampling",
    method="inverse-quadratic",
    sigma=0.02,
    device=DEVICE
)

# LOAD TWO TARGET HISTOGRAMS

references = torch.load(
    "histogan_original_xt300/reference_histograms.pt",
    map_location=DEVICE,
    weights_only=True
)

target = references[[0, 2]]

# FIX LATENT AND SPATIAL NOISE

z = torch.randn(1, 512, device=DEVICE).repeat(2, 1)

noise = torch.rand(
    1, 32, 32, 1,
    device=DEVICE
).repeat(2, 1, 1, 1)

with torch.no_grad():

    w = S(z)
    w = w.unsqueeze(1).repeat(1, G.num_layers - 2, 1)

    # Original histogram embeddings without scaling

    initial_embedding = H(target)

# MAKE EMBEDDINGS DIRECTLY TRAINABLE

embedding = torch.nn.Parameter(
    initial_embedding.detach().clone()
)

optimizer = torch.optim.Adam(
    [embedding],
    lr=LR
)

# GENERATE IMAGE

def generate():

    h = embedding.unsqueeze(1).repeat(1, 2, 1)

    return G(w, h, noise)


def histogram_error(fake):

    predicted = histogram(fake)

    return (
        (predicted.sqrt() - target.sqrt())
        .flatten(1)
        .norm(dim=1)
        / math.sqrt(2)
    )


@torch.no_grad()
def evaluate(step):

    fake = generate()
    bounded = fake.clamp(0, 1)

    errors = histogram_error(fake)

    rgb = (bounded * 2 - 1).mean(dim=(2, 3))

    difference = (
        bounded[0] - bounded[1]
    ).abs().mean()

    clipped = (
        (fake < 0) | (fake > 1)
    ).float().mean()

    print(f"\nStep {step}")
    print(f"Histogram loss: {errors.mean():.6f}")
    print(f"Image difference: {difference:.6f}")
    print(f"Clipped fraction: {clipped:.6f}")

    for i, name in enumerate(["LOW GREEN", "HIGH GREEN"]):

        r, g, b = rgb[i]

        print(
            f"{name} | "
            f"Loss: {errors[i]:.6f} | "
            f"G-R: {g-r:.6f} | "
            f"G-B: {g-b:.6f}"
        )

    save_image(
        bounded,
        f"embedding_test_step_{step}.png",
        nrow=2
    )


# OPTIMIZE EMBEDDINGS ONLY

evaluate(0)

for step in range(1, STEPS + 1):

    optimizer.zero_grad()

    fake = generate()

    loss = histogram_error(fake).mean()

    loss.backward()

    optimizer.step()

    if step % 50 == 0:
        evaluate(step)

print("\nOptimization complete.")

print("\nExpected low green:")
print("G-R: -0.069328")
print("G-B: -0.048236")

print("\nExpected high green:")
print("G-R: 0.140184")
print("G-B: 0.175261")