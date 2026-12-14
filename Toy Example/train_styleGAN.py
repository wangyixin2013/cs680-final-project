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


# ==================================================
# SETTINGS
# ==================================================

BATCH_SIZE = 64
EPOCHS = 20
LR = 1e-3

LATENT_DIM = 100
STYLE_DIM = 128

T_HANDOFF = 300

MIN_MARGIN = 0.0
MAX_MARGIN = 0.3
LAMBDA_GREEN = 5.0

R1_GAMMA = 0.01
R1_INTERVAL = 16

# Optional path-length regularization
PL_WEIGHT = 0.0
PL_INTERVAL = 4

EMA_KIMG = 10.0

SEED = 42
RESUME = True

OUTPUT_DIR = "stylegan2_xt_green"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==================================================
# EQUALIZED LEARNING RATE
# ==================================================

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


# ==================================================
# FILTERED UPSAMPLING AND DOWNSAMPLING
# ==================================================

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


# ==================================================
# MODULATED CONVOLUTION
# ==================================================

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

        # Convert w into layer-specific styles

        style = self.affine(w)

        weight = self.weight * self.scale

        # Weight modulation

        y = F.conv2d(
            x * style[:, :, None, None],
            weight,
            padding=self.padding
        )

        # Weight demodulation

        if self.demod:

            d = torch.rsqrt(
                F.linear(
                    style.square(),
                    weight.square().sum((2, 3))
                ) + 1e-8
            )

            y = y * d[:, :, None, None]

        return y


# ==================================================
# STYLEGAN2 CONVOLUTIONAL LAYER
# ==================================================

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

        # Independent spatial noise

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


# ==================================================
# CONVERT FEATURES TO RGB
# ==================================================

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


# ==================================================
# STYLEGAN2 SYNTHESIS BLOCK
# ==================================================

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

        # Multi-resolution RGB skip connection

        rgb = (
            self.up(rgb)
            + self.rgb(x, ws[:, 2])
        )

        return x, rgb


# ==================================================
# STYLEGAN2 GENERATOR
# ==================================================

class Generator(nn.Module):

    def __init__(
        self,
        latent_dim=LATENT_DIM,
        style_dim=STYLE_DIM
    ):
        super().__init__()

        # Learnable embedding of green condition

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

        # Resolution: 4 x 4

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

        # Resolution: 8 x 8, 16 x 16, 32 x 32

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

        # Normalize target margin to [-1, 1]

        c = target.reshape(-1, 1)

        c = (
            2 * (c - MIN_MARGIN)
            / (MAX_MARGIN - MIN_MARGIN)
            - 1
        )

        # Embed color condition

        c = activate(self.condition(c))

        # Mapping network: (z, c) -> w

        w = torch.cat([z, c], dim=1)

        for layer in self.mapping:

            w = activate(layer(w))

        # Provide styles to every synthesis layer

        ws = w[:, None, :].repeat(
            1,
            self.num_ws,
            1
        )

        # Start from learned constant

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

        # 8 x 8 -> 16 x 16 -> 32 x 32

        for i, block in enumerate(self.blocks):

            j = 2 + 3 * i

            x, rgb = block(
                x,
                rgb,
                ws[:, j:j + 3],
                noise_mode
            )

        # No Tanh:
        # Noisy diffusion states are unbounded.

        if return_ws:

            return rgb, ws

        return rgb


# ==================================================
# RESIDUAL DISCRIMINATOR BLOCK
# ==================================================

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

        # Skip branch

        s = self.down(self.skip(x))

        # Main convolutional branch

        y = activate(self.conv1(x))

        y = activate(self.conv2(y))

        y = self.down(y)

        # Residual combination

        return (y + s) / math.sqrt(2)


# ==================================================
# MINIBATCH STANDARD DEVIATION
# ==================================================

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
            y.var(dim=0, unbiased=False)
            + 1e-8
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


# ==================================================
# STYLEGAN2 RESIDUAL DISCRIMINATOR
# ==================================================

class Discriminator(nn.Module):

    def __init__(self):

        super().__init__()

        # 3 x 32 x 32 -> 64 x 32 x 32

        self.from_rgb = EqualConv(
            3,
            64,
            k=1
        )

        # Residual downsampling blocks

        self.blocks = nn.Sequential(

            DiscBlock(64, 128),

            DiscBlock(128, 256),

            DiscBlock(256, 256)
        )

        # Encourage sample diversity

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

        x = activate(self.from_rgb(x))

        x = self.blocks(x)

        x = self.std(x)

        x = activate(self.final_conv(x))

        x = x.flatten(1)

        x = activate(self.fc(x))

        return self.out(x).flatten()


# ==================================================
# SAMPLE RANDOM NOISE AND TARGET MARGINS
# ==================================================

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
        * torch.rand(n, device=DEVICE)
    )

    return z, c


# ==================================================
# GREEN CONDITIONING LOSS
# ==================================================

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


# ==================================================
# EXPONENTIAL MOVING AVERAGE
# ==================================================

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


# ==================================================
# EVALUATE ORIGINAL AND EMA GENERATORS
# ==================================================

@torch.no_grad()
def evaluate(G, G_ema, fixed_z, epoch):

    G.eval()

    for margin in [0., .1, .2, .3]:

        c = torch.full(
            (fixed_z.shape[0],),
            margin,
            device=DEVICE
        )

        print(f"\nTarget margin: {margin:.2f}")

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

            achieved = torch.minimum(gr, gb)

            success = (

                (achieved >= c)
                .float()
                .mean()
                .item()

                * 100
            )

            print(
                f"{name:8s} | "
                f"G-R: {gr.mean():.6f} | "
                f"G-B: {gb.mean():.6f}"
            )

            print(
                f"  Per-image min mean: "
                f"{achieved.mean():.4f} | "
                f"Success: {success:.1f}% | "
                f"Std: {x.std():.4f} | "
                f"Outside [-1,1]: "
                f"{(x.abs() > 1).float().mean():.4f}"
            )

            save_image(

                (x.clamp(-1, 1) + 1) / 2,

                os.path.join(
                    OUTPUT_DIR,
                    f"{prefix}_epoch_{epoch}"
                    f"_margin_{margin:.1f}.png"
                ),

                nrow=8
            )

    G.train()


# ==================================================
# MAIN TRAINING FUNCTION
# ==================================================

def main():

    from diffusers import DDPMScheduler

    torch.manual_seed(SEED)

    if DEVICE == "cuda":

        torch.cuda.manual_seed_all(SEED)

        torch.backends.cudnn.benchmark = True

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    checkpoint_path = os.path.join(
        OUTPUT_DIR,
        "latest_checkpoint.pt"
    )

    if (
        os.path.exists(checkpoint_path)
        and not RESUME
    ):

        raise RuntimeError(
            "Existing run found. Set RESUME=True "
            "or change OUTPUT_DIR."
        )

    print("Device:", DEVICE)

    if DEVICE == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )


    # ==================================================
    # LOAD CIFAR-10
    # ==================================================

    transform = transforms.Compose([

        transforms.ToTensor(),

        transforms.Normalize(
            (.5, .5, .5),
            (.5, .5, .5)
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


    # ==================================================
    # LOAD DIFFUSION NOISE SCHEDULER
    # ==================================================

    scheduler = DDPMScheduler.from_pretrained(
        "google/ddpm-cifar10-32"
    )


    # ==================================================
    # INITIALIZE GAN
    # ==================================================

    G = Generator().to(DEVICE)

    D = Discriminator().to(DEVICE)

    G_ema = copy.deepcopy(G)

    G_ema.eval()

    G_ema.requires_grad_(False)


    # ==================================================
    # OPTIMIZERS
    # ==================================================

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


    # ==================================================
    # FIXED LATENT VECTORS FOR EVALUATION
    # ==================================================

    fixed_z = torch.randn(

        64,
        LATENT_DIM,
        1,
        1,

        generator=torch.Generator().manual_seed(123)

    ).to(DEVICE)

    start_epoch = 0

    step = 0

    pl_mean = torch.zeros(
        (),
        device=DEVICE
    )


    # ==================================================
    # RESUME TRAINING
    # ==================================================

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

        pl_mean = ckpt["pl_mean"].to(DEVICE)

        fixed_z = ckpt["fixed_z"].to(DEVICE)

        torch.set_rng_state(ckpt["rng_cpu"])

        if (
            DEVICE == "cuda"
            and ckpt["rng_cuda"] is not None
        ):

            torch.cuda.set_rng_state_all(
                ckpt["rng_cuda"]
            )

        print(
            "Resuming after epoch",
            start_epoch
        )


    print(
        "CIFAR images:", len(dataset),
        "| Batches:", len(loader)
    )

    print(
        "Generator parameters:",
        sum(p.numel() for p in G.parameters())
    )

    print(
        "Discriminator parameters:",
        sum(p.numel() for p in D.parameters())
    )


    # ==================================================
    # TRAINING LOOP
    # ==================================================

    for epoch in range(start_epoch + 1, EPOCHS + 1):

        start = time.time()

        totals = torch.zeros(
            4,
            device=DEVICE
        )

        seen = 0

        G.train()

        D.train()

        for batch_idx, (clean, _) in enumerate(loader):

            step += 1

            clean = clean.to(
                DEVICE,
                non_blocking=True
            )

            n = clean.shape[0]


            # ==========================================
            # GENERATE REAL x_t
            # ==========================================

            t = torch.full(

                (n,),

                T_HANDOFF,

                dtype=torch.long,

                device=DEVICE
            )

            real = scheduler.add_noise(

                clean,

                torch.randn_like(clean),

                t
            )


            # ==========================================
            # TRAIN DISCRIMINATOR
            # ==========================================

            D.requires_grad_(True)

            opt_D.zero_grad(set_to_none=True)

            z, c = sample_inputs(n)

            with torch.no_grad():

                fake = G(z, c)

            # Non-saturating logistic loss

            loss_D = (

                F.softplus(-D(real)).mean()

                + F.softplus(D(fake)).mean()
            )

            loss_D.backward()


            # ==========================================
            # R1 DISCRIMINATOR REGULARIZATION
            # ==========================================

            if (
                step % R1_INTERVAL == 0
                and R1_GAMMA > 0
            ):

                r = real[:min(16, n)]

                r = r.detach().requires_grad_(True)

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


            # ==========================================
            # TRAIN GENERATOR
            # ==========================================

            D.requires_grad_(False)

            opt_G.zero_grad(set_to_none=True)

            z, c = sample_inputs(n)

            fake = G(z, c)

            # Adversarial realism objective

            realism = F.softplus(
                -D(fake)
            ).mean()

            # Original green-margin objective

            green = green_loss(fake, c)

            # Total generator objective

            loss_G = (

                realism

                + LAMBDA_GREEN * green
            )

            loss_G.backward()


            # ==========================================
            # OPTIONAL PATH-LENGTH REGULARIZATION
            # ==========================================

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

                noise = (

                    torch.randn_like(img)

                    / math.sqrt(
                        img.shape[2]
                        * img.shape[3]
                    )
                )

                grad = torch.autograd.grad(

                    (img * noise).sum(),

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


            # ==========================================
            # UPDATE EMA
            # ==========================================

            update_ema(
                G_ema,
                G,
                n
            )


            # ==========================================
            # RECORD TRAINING LOSSES
            # ==========================================

            values = torch.stack([

                loss_D.detach(),

                realism.detach(),

                green.detach(),

                loss_G.detach()
            ])

            totals += n * values

            seen += n

            if batch_idx % 100 == 0:

                d, r, g, total = values.tolist()

                print(

                    f"Epoch {epoch}/{EPOCHS} | "

                    f"Batch {batch_idx}/{len(loader)} | "

                    f"D: {d:.4f} | "

                    f"Realism: {r:.4f} | "

                    f"Green: {g:.4f} | "

                    f"G Total: {total:.4f}",

                    flush=True
                )


        # ==============================================
        # EVALUATE AT END OF EPOCH
        # ==============================================

        evaluate(
            G,
            G_ema,
            fixed_z,
            epoch
        )

        # Reference noisy CIFAR statistics

        print(

            f"Real x_t (last batch) | "

            f"Std: {real.std():.4f} | "

            f"Outside [-1,1]: "

            f"{(real.abs() > 1).float().mean():.4f}"
        )

        d, r, g, total = (
            totals / seen
        ).tolist()

        print(

            f"\nEpoch {epoch} averages | "

            f"D: {d:.4f} | "

            f"Realism: {r:.4f} | "

            f"Green: {g:.4f} | "

            f"G Total: {total:.4f}"
        )

        print(

            f"Epoch time: "

            f"{time.time() - start:.1f} seconds\n",

            flush=True
        )


        # ==============================================
        # SAVE ALL MODEL CHECKPOINTS
        # ==============================================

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


        # ==============================================
        # SAVE FULL TRAINING STATE
        # ==============================================

        ckpt = dict(

            epoch=epoch,

            step=step,

            G=G.state_dict(),

            D=D.state_dict(),

            G_ema=G_ema.state_dict(),

            opt_G=opt_G.state_dict(),

            opt_D=opt_D.state_dict(),

            pl_mean=pl_mean,

            fixed_z=fixed_z,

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

    print("Training complete.")


if __name__ == "__main__":

    main()