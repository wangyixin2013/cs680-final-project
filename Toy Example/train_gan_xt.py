import os
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from diffusers import DDPMPipeline


# ============================================================
# SETTINGS
# ============================================================

BATCH_SIZE = 128
EPOCHS = 100
LR = 5e-5

LATENT_DIM = 100
T_HANDOFF = 300

# Green-control settings
MIN_MARGIN = 0.0
MAX_MARGIN = 0.3
LAMBDA_GREEN = 5.0

# EMA settings
EMA_DECAY = 0.999

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = "gan_xt_green_conditional_ema_1000"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Device:", DEVICE)


# ============================================================
# CIFAR-10
# ============================================================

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
    pin_memory=True
)

print("CIFAR images:", len(dataset))


# ============================================================
# LOAD DIFFUSION SCHEDULER
# ============================================================

pipe = DDPMPipeline.from_pretrained(
    "google/ddpm-cifar10-32"
)

scheduler = pipe.scheduler
del pipe


# ============================================================
# GENERATOR
# ============================================================

class Generator(nn.Module):

    def __init__(self, latent_dim=100):
        super().__init__()

        self.net = nn.Sequential(

            # Input: 100 random values + 1 target margin
            nn.ConvTranspose2d(
                latent_dim + 1, 256, 4, 1, 0,
                bias=False
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            # 4x4 -> 8x8
            nn.ConvTranspose2d(
                256, 128, 4, 2, 1,
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            # 8x8 -> 16x16
            nn.ConvTranspose2d(
                128, 64, 4, 2, 1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            # 16x16 -> 32x32
            nn.ConvTranspose2d(
                64, 3, 4, 2, 1,
                bias=False
            )
        )

    def forward(self, z, target):

        target = target.view(-1, 1, 1, 1)

        z = torch.cat([z, target], dim=1)

        return self.net(z)


# ============================================================
# DISCRIMINATOR
# ============================================================

class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(

            nn.Conv2d(
                3, 64, 4, 2, 1,
                bias=False
            ),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                64, 128, 4, 2, 1,
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                128, 256, 4, 2, 1,
                bias=False
            ),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                256, 1, 4, 1, 0,
                bias=False
            )
        )

    def forward(self, x):
        return self.net(x).view(-1)


# ============================================================
# CREATE MODELS
# ============================================================

G = Generator(LATENT_DIM).to(DEVICE)
D = Discriminator().to(DEVICE)

criterion = nn.BCEWithLogitsLoss()


# ============================================================
# CREATE EMA GENERATOR
# ============================================================

G_ema = copy.deepcopy(G)

G_ema.eval()

G_ema.requires_grad_(False)


# ============================================================
# OPTIMIZERS
# ============================================================

optimizer_G = torch.optim.Adam(
    G.parameters(),
    lr=LR,
    betas=(0.5, 0.999)
)

optimizer_D = torch.optim.Adam(
    D.parameters(),
    lr=LR,
    betas=(0.5, 0.999)
)


# ============================================================
# FIXED RANDOM INPUT FOR MONITORING
# ============================================================

fixed_z = torch.randn(
    64, LATENT_DIM, 1, 1,
    device=DEVICE
)


# ============================================================
# TRAINING
# ============================================================

for epoch in range(EPOCHS):

    total_D = 0.0
    total_G = 0.0
    total_realism = 0.0
    total_green = 0.0

    for batch_idx, (clean_images, _) in enumerate(loader):

        clean_images = clean_images.to(
            DEVICE,
            non_blocking=True
        )

        batch_size = clean_images.size(0)

        # ====================================================
        # CREATE REAL x_t
        # ====================================================

        noise = torch.randn_like(clean_images)

        t = torch.full(
            (batch_size,),
            T_HANDOFF,
            device=DEVICE,
            dtype=torch.long
        )

        real_xt = scheduler.add_noise(
            clean_images, noise, t
        )

        # ====================================================
        # TRAIN DISCRIMINATOR
        # ====================================================

        optimizer_D.zero_grad()

        real_logits = D(real_xt)

        loss_real = criterion(
            real_logits,
            torch.ones_like(real_logits)
        )

        # Random target green margin for each image
        target = MIN_MARGIN + (
            MAX_MARGIN - MIN_MARGIN
        ) * torch.rand(batch_size, device=DEVICE)

        z = torch.randn(
            batch_size, LATENT_DIM, 1, 1,
            device=DEVICE
        )

        fake_xt = G(z, target)

        fake_logits = D(fake_xt.detach())

        loss_fake = criterion(
            fake_logits,
            torch.zeros_like(fake_logits)
        )

        loss_D = (loss_real + loss_fake) / 2

        loss_D.backward()
        optimizer_D.step()

        # ====================================================
        # TRAIN GENERATOR
        # ====================================================

        optimizer_G.zero_grad()

        fake_logits = D(fake_xt)

        loss_realism = criterion(
            fake_logits,
            torch.ones_like(fake_logits)
        )

        # ====================================================
        # GREEN LOSS
        # ====================================================

        rgb = fake_xt.mean(dim=(2, 3))

        red = rgb[:, 0]
        green = rgb[:, 1]
        blue = rgb[:, 2]

        loss_green = (
            torch.relu(target - (green - red))
            +
            torch.relu(target - (green - blue))
        ).mean()

        # ====================================================
        # TOTAL GENERATOR LOSS
        # ====================================================

        loss_G = (
            loss_realism
            +
            LAMBDA_GREEN * loss_green
        )

        loss_G.backward()
        optimizer_G.step()

        # ====================================================
        # UPDATE EMA GENERATOR
        # ====================================================

        with torch.no_grad():

            for ema_param, param in zip(
                G_ema.parameters(),
                G.parameters()
            ):

                ema_param.mul_(EMA_DECAY)

                ema_param.add_(
                    param,
                    alpha=1 - EMA_DECAY
                )

            # Copy BatchNorm running statistics
            for ema_buffer, buffer in zip(
                G_ema.buffers(),
                G.buffers()
            ):

                ema_buffer.copy_(buffer)

        # ====================================================
        # RECORD LOSSES
        # ====================================================

        total_D += loss_D.item()
        total_G += loss_G.item()
        total_realism += loss_realism.item()
        total_green += loss_green.item()

        if batch_idx % 100 == 0:

            print(
                f"Epoch {epoch+1}/{EPOCHS} "
                f"| Batch {batch_idx}/{len(loader)} "
                f"| D: {loss_D.item():.4f} "
                f"| Realism: {loss_realism.item():.4f} "
                f"| Green: {loss_green.item():.4f} "
                f"| G Total: {loss_G.item():.4f}"
            )

    # ========================================================
    # END OF EPOCH: TEST ORIGINAL AND EMA GENERATORS
    # ========================================================

    G.eval()
    G_ema.eval()

    with torch.no_grad():

        for margin in [0.0, 0.1, 0.2, 0.3]:

            target = torch.full(
                (len(fixed_z),),
                margin,
                device=DEVICE
            )

            # ================================================
            # ORIGINAL GENERATOR
            # ================================================

            samples_original = G(fixed_z, target)

            rgb_original = samples_original.mean(
                dim=(0, 2, 3)
            )

            r_original, g_original, b_original = (
                rgb_original.cpu().tolist()
            )

            # ================================================
            # EMA GENERATOR
            # ================================================

            samples_ema = G_ema(fixed_z, target)

            rgb_ema = samples_ema.mean(
                dim=(0, 2, 3)
            )

            r_ema, g_ema, b_ema = (
                rgb_ema.cpu().tolist()
            )

            # ================================================
            # PRINT COLOR STATISTICS
            # ================================================

            print(f"\nTarget margin: {margin:.2f}")

            print(
                f"Original | "
                f"G-R: {g_original-r_original:.6f} "
                f"| G-B: {g_original-b_original:.6f}"
            )

            print(
                f"EMA      | "
                f"G-R: {g_ema-r_ema:.6f} "
                f"| G-B: {g_ema-b_ema:.6f}"
            )

            # ================================================
            # SAVE ORIGINAL GENERATOR IMAGES
            # ================================================

            visual_original = samples_original.clamp(-1, 1)
            visual_original = (visual_original + 1) / 2

            save_image(
                visual_original,
                os.path.join(
                    OUTPUT_DIR,
                    f"xt_epoch_{epoch+1}_margin_{margin:.1f}.png"
                ),
                nrow=8
            )

            # ================================================
            # SAVE EMA GENERATOR IMAGES
            # ================================================

            visual_ema = samples_ema.clamp(-1, 1)
            visual_ema = (visual_ema + 1) / 2

            save_image(
                visual_ema,
                os.path.join(
                    OUTPUT_DIR,
                    f"xt_ema_epoch_{epoch+1}_margin_{margin:.1f}.png"
                ),
                nrow=8
            )

    G.train()

    # ========================================================
    # SAVE ORIGINAL GENERATOR
    # ========================================================

    torch.save(
        G.state_dict(),
        os.path.join(
            OUTPUT_DIR,
            f"generator_epoch_{epoch+1}.pt"
        )
    )

    # ========================================================
    # SAVE EMA GENERATOR
    # ========================================================

    torch.save(
        G_ema.state_dict(),
        os.path.join(
            OUTPUT_DIR,
            f"generator_ema_epoch_{epoch+1}.pt"
        )
    )

    # ========================================================
    # SAVE DISCRIMINATOR
    # ========================================================

    torch.save(
        D.state_dict(),
        os.path.join(
            OUTPUT_DIR,
            f"discriminator_epoch_{epoch+1}.pt"
        )
    )

    # ========================================================
    # PRINT AVERAGE LOSSES
    # ========================================================

    print(
        f"\nEpoch {epoch+1} averages "
        f"| D: {total_D / len(loader):.4f} "
        f"| Realism: {total_realism / len(loader):.4f} "
        f"| Green: {total_green / len(loader):.4f} "
        f"| G Total: {total_G / len(loader):.4f}\n"
    )


print("GAN training complete.")