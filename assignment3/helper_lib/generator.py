
import math
import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid


def generate_samples(model, device="cpu", num_samples=10):
    """
    Generate handwritten digit images using a trained GAN.

    Args:
        model: Trained GAN generator.
        device: 'cpu', 'mps', or 'cuda'.
        num_samples: Number of images to generate.

    Returns:
        Generated image tensor.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be positive")

    device = torch.device(device)
    model = model.to(device)
    model.eval()

    # Generate random latent vectors
    noise = torch.randn(num_samples, 100, device=device)

    # Generate images without gradients
    with torch.no_grad():
        generated_images = model(noise)

    # Convert from [-1, 1] to [0, 1]
    images = (generated_images.cpu() + 1) / 2
    images = images.clamp(0, 1)

    # Arrange images in a grid
    nrow = min(5, num_samples)
    grid = make_grid(images, nrow=nrow, padding=2)

    # Plot generated samples
    plt.figure(figsize=(8, 6))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis("off")
    plt.title("GAN Generated MNIST Digits")
    plt.tight_layout()
    plt.show()

    return generated_images
