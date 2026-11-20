from typing import Union
from fastapi import FastAPI
from pydantic import BaseModel
from app.bigram_model import BigramModel
import spacy

import io
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from fastapi import UploadFile, File, HTTPException
from app.cnn_model import CNNModel

app = FastAPI()
nlp = spacy.load("en_core_web_md")

# Sample corpus for the bigram model
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]

bigram_model = BigramModel(corpus)


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int

class EmbeddingRequest(BaseModel):
    word: str


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(
        request.start_word,
        request.length
    )
    return {"generated_text": generated_text}

@app.post("/embedding")
def get_embedding(request: EmbeddingRequest):
    vector = nlp.vocab[request.word].vector

    return {
        "word": request.word,
        "embedding": vector.tolist(),
        "dimensions": len(vector)
    }
        


# Assignment 2: CIFAR-10 CNN Image Classification

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

MODEL_PATH = Path(__file__).resolve().parent / "cnn_weights.pth"

device = torch.device("cpu")

cnn_model = CNNModel().to(device)

if MODEL_PATH.exists():
    cnn_model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    cnn_model.eval()
else:
    raise RuntimeError(f"CNN model weights not found: {MODEL_PATH}")

image_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])


@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_tensor = image_transform(image).unsqueeze(0).to(device)

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    with torch.no_grad():
        outputs = cnn_model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    return {
        "predicted_class": CIFAR10_CLASSES[predicted.item()],
        "confidence": round(confidence.item(), 4),
        "class_id": predicted.item()
    }



# ==========================================
# Assignment 3: GAN Image Generation API
# ==========================================

from app.gan_model import Generator
from fastapi.responses import Response
from torchvision.utils import make_grid
from PIL import Image
from pathlib import Path
import io

GAN_MODEL_PATH = Path(__file__).resolve().parent / "gan_generator.pth"

gan_generator = Generator(latent_dim=100).to(device)

gan_generator.load_state_dict(
    torch.load(
        GAN_MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

gan_generator.eval()


@app.get("/generate_gan")
def generate_gan(num_samples: int = 10):
    """
    Generate MNIST-style handwritten digits
    using the trained GAN model.
    """
    if not 1 <= num_samples <= 64:
        raise HTTPException(
            status_code=400,
            detail="num_samples must be between 1 and 64"
        )

    noise = torch.randn(num_samples, 100, device=device)

    with torch.no_grad():
        generated_images = gan_generator(noise)

    grid = make_grid(
        generated_images.cpu(),
        nrow=min(8, num_samples),
        normalize=True,
        value_range=(-1, 1)
    )

    image_array = (
        grid.permute(1, 2, 0).numpy() * 255
    ).astype("uint8")

    image = Image.fromarray(image_array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return Response(
        content=buffer.getvalue(),
        media_type="image/png"
    )
# Assignment 4: Diffusion image generation
from app.train_diffusion import DiffusionUNet


@app.get("/generate_diffusion", response_class=Response)
def generate_diffusion(num_samples: int = 4):
    if not 1 <= num_samples <= 8:
        raise HTTPException(400, detail="num_samples must be between 1 and 8")

    weights_path = Path(__file__).with_name("diffusion_weights.pth")
    if not weights_path.is_file():
        raise HTTPException(503, detail="Diffusion weights are missing. Train the model first.")

    model = DiffusionUNet().to(device)
    model.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True)
    )
    model.eval()

    # Match the 1,000-step noise schedule used during training.
    betas = torch.linspace(1e-4, 0.02, 1000)
    alpha_bar = (1 - betas).cumprod(dim=0).to(device)
    timesteps = torch.linspace(999, 0, 50).round().long().tolist()

    with torch.no_grad():
        images = torch.randn(num_samples, 3, 32, 32, device=device)
        for i, step in enumerate(timesteps):
            t = torch.full((num_samples,), step, dtype=torch.long, device=device)
            noise = model(images, t)
            alpha = alpha_bar[step]
            clean = (images - (1 - alpha).sqrt() * noise) / alpha.sqrt()

            if i + 1 == len(timesteps):
                images = clean
            else:
                next_alpha = alpha_bar[timesteps[i + 1]]
                images = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * noise

        grid = make_grid(images.cpu().clamp(-1, 1), nrow=min(4, num_samples))
        pixels = ((grid.permute(1, 2, 0) + 1) * 127.5).byte().numpy()

    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")
# Assignment 4: Energy-based image generation
from app.train_ebm import EnergyModel, sample_langevin


@app.get("/generate_ebm", response_class=Response)
def generate_ebm(num_samples: int = 4):
    if not 1 <= num_samples <= 8:
        raise HTTPException(400, detail="num_samples must be between 1 and 8")

    weights_path = Path(__file__).with_name("ebm_weights.pth")
    if not weights_path.is_file():
        raise HTTPException(503, detail="EBM weights are missing. Train the model first.")

    model = EnergyModel().to(device)
    model.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True)
    )
    model.eval().requires_grad_(False)

    noise = torch.rand(num_samples, 3, 32, 32, device=device) * 2 - 1
    images = sample_langevin(model, noise, steps=20)

    grid = make_grid(images.cpu(), nrow=min(4, num_samples))
    pixels = ((grid.permute(1, 2, 0) + 1) * 127.5).byte().numpy()
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")