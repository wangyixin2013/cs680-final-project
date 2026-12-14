CS680 final project

Experiments with the pretrained google/ddpm-cifar10-32 diffusion model:

- Adapt the model to simple colored shapes with LoRA.
- Generate a noisy image with a GAN and let diffusion finish denoising it.
- Compare pure diffusion with a GAN that favors green images.

This repository contains the Python scripts, selected trained weights, and example images in Toy Example. Downloaded datasets and repeated training checkpoints stay on the local computer.

Set up another computer

Sign in to a GitHub account with access to this private repository. Install Git and Python 3.12, then clone it:

```sh
git clone https://github.com/wangyixin2013/cs680-final-project.git
cd cs680-final-project
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or activate it on Linux or macOS:

```sh
source .venv/bin/activate
```

Install the dependencies and enter the script folder:

```sh
python -m pip install -r requirements.txt
cd "Toy Example"
```

The scripts choose CUDA when it is available and use the CPU otherwise. GPU use needs a PyTorch build that matches the GPU and its driver. CPU inference can be slow. The first run downloads google/ddpm-cifar10-32 from Hugging Face, so it needs internet access. Run all scripts from Toy Example because their paths are relative to that folder.

Use the saved models

Choose one command for the experiment you want to run:

```sh
python test_diffusion.py
python test_shapes_lora.py
python test_gan_300.py
python test_gan_diffusion.py
```

- test_diffusion.py samples one image from the base diffusion model.
- test_shapes_lora.py loads models/ddpm-shapes-lora and saves a grid of shape samples.
- test_gan_300.py loads gan_xt/generator.pt and denoises from timestep 300.
- test_gan_diffusion.py compares pure diffusion with the green GAN at timestep 300. It loads gan_xt_green/generator_epoch_17.pt, which is included.

These scripts write images into the current folder and may replace existing example images with the same names. Their samples vary because the scripts do not set a fixed random seed. Timing results depend on the computer and settings.

Train or inspect the models

Create the shape dataset, inspect it, and train the LoRA adapter:

```sh
python make_shapes.py
python view_shapes.py
python train_shapes_ddpm.py
```

make_shapes.py creates 10,000 images in data/shapes. train_shapes_ddpm.py trains for three epochs and saves the final adapter in models/ddpm-shapes-lora. Training replaces saved files at those paths.

Train the green GAN:

```sh
python train_gan_xt.py
```

This script downloads CIFAR-10 into data and trains for 50 epochs at timestep 300. It saves generator_epoch_N.pt, discriminator_epoch_N.pt, and preview images in gan_xt_green. It does not update generator.pt automatically. A new run can replace generator_epoch_17.pt, which the comparison script uses. Change GAN_PATH in a sampling script to choose a different checkpoint.

test_gan.py is a separate inspection script configured at timestep 100. It needs a local CIFAR-10 download and loads gan_xt_green/generator.pt. That timestep differs from the current training script, so check the checkpoint and timestep before interpreting its output. The repository includes older final GAN weights; the current training script trains the green variant.

Files kept out of Git

- Toy Example/data: CIFAR-10 downloads and generated shape images.
- Repeated GAN epoch weights, except the epoch 17 generator used by the comparison.
- Per-epoch LoRA adapters and training preview grids.
- Local environments, Python caches, and .env files.

The final GAN weights, final LoRA adapter, epoch 17 generator, and root-level sample images are included so they are available after cloning. Hugging Face's cached base model is downloaded separately.

Environment recorded on November 7, 2026

These are the installed versions on the original computer when the repository was prepared. They do not establish which versions were used for every earlier training run.

| Component | Version |
| --- | --- |
| Python | 3.12.4 |
| PyTorch | 2.13.0+cu126 |
| torchvision | 0.28.0+cu126 |
| NumPy | 2.5.2 |
| Pillow | 12.3.0 |
| diffusers | 0.40.0 |
| PEFT | 0.20.0 |
| transformers | 5.16.1 |
| accelerate | 1.14.0 |
| safetensors | 0.8.0 |
| huggingface-hub | 1.29.0 |
| matplotlib | 3.11.2 |

requirements.txt pins the recorded package versions without requiring the original computer's CUDA wheel suffix.

Save changes and continue elsewhere

From the repository root, save your work to GitHub:

```sh
git add .
git commit -m "Describe the changes"
git push
```

Before working on another computer, run git pull in its copy of the repository. Data excluded by .gitignore will need to be downloaded or generated on that computer.

Results saved on December 14, 2026

The repository also includes the current HistoGAN and StyleGAN experiment scripts, training logs, generated image grids, histogram optimization images, and embedding comparison CSV files and plots. These are saved experiment outputs; this upload does not rerun or validate training.

Selected weights are included for inference:

| Experiment | Saved generators | Script |
| --- | --- | --- |
| Original HistoGAN at x300 | Epoch 5, epoch 6, and epoch 6 EMA | diagnose_histoGAN.py uses epoch 5 |
| Custom HistoGAN at x300 | Epoch 11 and epoch 11 EMA | test_histoGAN.py uses epoch 11 |
| StyleGAN at x300 | Epoch 18 and epoch 18 EMA | test_gan_diffusion.py uses epoch 18 |

Both HistoGAN reference histogram files and the expected histogram grids are included. Full optimizer checkpoints, discriminator weights, and other repeated training weights remain on the local computer. The uploaded weights support inference; resuming with the exact optimizer state requires the local full checkpoint.

The official HistoGAN source is a submodule at Toy Example/HistoGAN_original, pinned to commit 37fe53c496a34e7ee3182d008ef61f858ccd5215. Restore it after cloning or pulling:

```sh
git submodule update --init --recursive
```

Follow that submodule's README for its additional dependencies. The original HistoGAN training script and diagnostic require CUDA. The existing requirements.txt records the earlier diffusion environment rather than every dependency of these later experiments.
