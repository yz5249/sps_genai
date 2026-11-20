import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class DiffusionUNet(nn.Module):
    def __init__(self):
        super().__init__()
        frequencies = 10000 ** (-torch.arange(32, dtype=torch.float32) / 32)
        self.register_buffer("frequencies", frequencies)

        self.time_mlp = nn.Sequential(
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.down = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.middle = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.up = nn.ConvTranspose2d(
            64, 32, kernel_size=4, stride=2, padding=1
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
        )

    def forward(self, noisy_images, timesteps):
        angles = timesteps.float()[:, None] * self.frequencies[None, :]
        time_embedding = torch.cat((angles.cos(), angles.sin()), dim=1)
        conditioning = self.time_mlp(time_embedding)[:, :, None, None]

        skip = self.encoder(noisy_images)
        hidden = self.middle(self.down(skip) + conditioning)
        return self.decoder(torch.cat((self.up(hidden), skip), dim=1))


def train(epochs, smoke_test):
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    app_dir = Path(__file__).resolve().parent
    dataset = datasets.CIFAR10(
        root=app_dir.parent / "data",
        train=True,
        download=False,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ]),
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0)

    model = DiffusionUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    betas = torch.linspace(1e-4, 0.02, 1000)
    alpha_bar = (1 - betas).cumprod(dim=0).to(device)

    print(f"Training on {device} with {len(dataset)} CIFAR-10 images", flush=True)
    for epoch in range(epochs):
        total_loss = 0.0
        for step, (images, _) in enumerate(loader, start=1):
            images = images.to(device)
            timesteps = torch.randint(0, len(betas), (len(images),), device=device)
            noise = torch.randn_like(images)

            signal = alpha_bar[timesteps].view(-1, 1, 1, 1)
            noisy_images = signal.sqrt() * images + (1 - signal).sqrt() * noise

            optimizer.zero_grad()
            predicted_noise = model(noisy_images, timesteps)
            loss = F.mse_loss(predicted_noise, noise)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if smoke_test or step % 100 == 0:
                print(f"Epoch {epoch + 1}, batch {step}, loss {loss.item():.4f}",
                      flush=True)
            if smoke_test and step == 3:
                print("Smoke test passed.", flush=True)
                return

        print(f"Epoch {epoch + 1}: mean loss {total_loss / len(loader):.4f}",
              flush=True)
        torch.save(model.state_dict(), app_dir / "diffusion_weights.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    train(args.epochs, args.smoke_test)