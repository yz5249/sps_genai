
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from gan_model import Generator, Discriminator


SEED = 42
EPOCHS = 10
BATCH_SIZE = 128
LATENT_DIM = 100
LEARNING_RATE = 0.0002

random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
print("Using device:", device, flush=True)

os.makedirs("gan_outputs", exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.MNIST(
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
    drop_last=True
)

generator = Generator(LATENT_DIM).to(device)
discriminator = Discriminator().to(device)

criterion = nn.BCELoss()

optimizer_g = optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)

optimizer_d = optim.Adam(
    discriminator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)

fixed_noise = torch.randn(64, LATENT_DIM, device=device)

for epoch in range(EPOCHS):
    generator.train()
    discriminator.train()

    g_loss_total = 0.0
    d_loss_total = 0.0

    progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

    for real_images, _ in progress:
        real_images = real_images.to(device)
        batch_size = real_images.size(0)

        real_labels = torch.ones(batch_size, 1, device=device)
        fake_labels = torch.zeros(batch_size, 1, device=device)

        # Train Discriminator
        optimizer_d.zero_grad()

        real_predictions = discriminator(real_images)
        d_real_loss = criterion(real_predictions, real_labels)

        noise = torch.randn(batch_size, LATENT_DIM, device=device)
        fake_images = generator(noise)

        fake_predictions = discriminator(fake_images.detach())
        d_fake_loss = criterion(fake_predictions, fake_labels)

        d_loss = d_real_loss + d_fake_loss
        d_loss.backward()
        optimizer_d.step()

        # Train Generator
        optimizer_g.zero_grad()

        fake_predictions = discriminator(fake_images)
        g_loss = criterion(fake_predictions, real_labels)

        g_loss.backward()
        optimizer_g.step()

        d_loss_total += d_loss.item()
        g_loss_total += g_loss.item()

        progress.set_postfix(
            D_loss=f"{d_loss.item():.4f}",
            G_loss=f"{g_loss.item():.4f}"
        )

    print(
        f"Epoch {epoch + 1}: "
        f"D Loss = {d_loss_total / len(loader):.4f}, "
        f"G Loss = {g_loss_total / len(loader):.4f}",
        flush=True
    )

    generator.eval()
    with torch.no_grad():
        samples = generator(fixed_noise).cpu()

    save_image(
        samples,
        f"gan_outputs/epoch_{epoch + 1:02d}.png",
        nrow=8,
        normalize=True,
        value_range=(-1, 1)
    )

torch.save(generator.state_dict(), "gan_outputs/generator.pth")
torch.save(discriminator.state_dict(), "gan_outputs/discriminator.pth")

print("Training completed! Models and images saved.")
