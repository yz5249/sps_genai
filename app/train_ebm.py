import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class EnergyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 1),
        )

    def forward(self, images):
        return self.network(images).squeeze(-1)


def sample_langevin(model, images, steps):
    for _ in range(steps):
        with torch.enable_grad():
            images = images.detach().requires_grad_(True)
            energy = model(images).sum()
            gradient, = torch.autograd.grad(energy, images)

        with torch.no_grad():
            images = images - 10.0 * gradient.clamp(-0.03, 0.03)
            images = (images + 0.01 * torch.randn_like(images)).clamp(-1, 1)

    return images.detach()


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
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    model = EnergyModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    print(f"Training EBM on {device} with {len(dataset)} images", flush=True)
    for epoch in range(epochs):
        for batch, (real_images, _) in enumerate(loader, start=1):
            real_images = real_images.to(device)
            initial_noise = torch.rand_like(real_images) * 2 - 1
            fake_images = sample_langevin(model, initial_noise, steps=20)

            real_energy = model(real_images)
            fake_energy = model(fake_images)
            regularizer = (real_energy.square() + fake_energy.square()).mean()
            loss = real_energy.mean() - fake_energy.mean() + 0.1 * regularizer

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if smoke_test or batch % 100 == 0:
                print(
                    f"Epoch {epoch + 1}, batch {batch}, loss {loss.item():.4f}",
                    flush=True,
                )
            if smoke_test and batch == 3:
                print("EBM smoke test passed.", flush=True)
                return

        torch.save(model.state_dict(), app_dir / "ebm_weights.pth")
        print(f"Epoch {epoch + 1} complete. Saved ebm_weights.pth", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    train(args.epochs, args.smoke_test)