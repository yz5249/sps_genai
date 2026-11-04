
from gan_model import Generator, Discriminator


def get_model(model_name):
    """
    Return the requested GAN model.
    """
    if model_name.upper() == "GAN":
        generator = Generator(latent_dim=100)
        discriminator = Discriminator()
        return generator, discriminator

    raise ValueError(f"Unsupported model: {model_name}")

