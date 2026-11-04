
import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()

        self.fc = nn.Linear(latent_dim, 128 * 7 * 7)

        self.model = nn.Sequential(
            nn.ConvTranspose2d(
                128, 64, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                64, 1, kernel_size=4, stride=2, padding=1
            ),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 128, 7, 7)
        return self.model(x)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(
                1, 64, kernel_size=4, stride=2, padding=1
            ),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                64, 128, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    generator = Generator()
    discriminator = Discriminator()

    batch_size = 16
    noise = torch.randn(batch_size, 100)

    generated_images = generator(noise)
    predictions = discriminator(generated_images)

    print("Noise shape:", noise.shape)
    print("Generated image shape:", generated_images.shape)
    print("Discriminator output shape:", predictions.shape)

    assert generated_images.shape == (batch_size, 1, 28, 28)
    assert predictions.shape == (batch_size, 1)

    print("All architecture tests passed!")
