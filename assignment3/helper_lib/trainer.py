
import torch
from torch import nn, optim


def train_gan(
    model,
    data_loader,
    criterion=None,
    optimizer=None,
    device="cpu",
    epochs=10
):
    """
    Train a GAN on image data.

    model: tuple of (generator, discriminator)
    data_loader: PyTorch DataLoader
    """

    generator, discriminator = model

    device = torch.device(device)
    generator = generator.to(device)
    discriminator = discriminator.to(device)

    if criterion is None:
        criterion = nn.BCELoss()

    if optimizer is None:
        optimizer_g = optim.Adam(
            generator.parameters(),
            lr=0.0002,
            betas=(0.5, 0.999)
        )
        optimizer_d = optim.Adam(
            discriminator.parameters(),
            lr=0.0002,
            betas=(0.5, 0.999)
        )
    else:
        optimizer_g, optimizer_d = optimizer

    for epoch in range(epochs):
        generator.train()
        discriminator.train()

        total_g_loss = 0.0
        total_d_loss = 0.0

        for real_images, _ in data_loader:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)

            real_labels = torch.ones(
                batch_size, 1, device=device
            )
            fake_labels = torch.zeros(
                batch_size, 1, device=device
            )

            # Train Discriminator
            optimizer_d.zero_grad()

            real_predictions = discriminator(real_images)
            d_real_loss = criterion(
                real_predictions, real_labels
            )

            noise = torch.randn(batch_size, 100, device=device)
            fake_images = generator(noise)

            fake_predictions = discriminator(
                fake_images.detach()
            )
            d_fake_loss = criterion(
                fake_predictions, fake_labels
            )

            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            optimizer_d.step()

            # Train Generator
            optimizer_g.zero_grad()

            generated_predictions = discriminator(
                fake_images
            )
            g_loss = criterion(
                generated_predictions, real_labels
            )

            g_loss.backward()
            optimizer_g.step()

            total_g_loss += g_loss.item()
            total_d_loss += d_loss.item()

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"D Loss: {total_d_loss / len(data_loader):.4f} | "
            f"G Loss: {total_g_loss / len(data_loader):.4f}"
        )

    return generator, discriminator
