
import torch
import torch.nn.functional as F

from transformers import AutoProcessor
from transformers import CLIPVisionModelWithProjection
from PIL import Image

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model_name = "openai/clip-vit-base-patch32"

processor = AutoProcessor.from_pretrained(model_name)

model = CLIPVisionModelWithProjection.from_pretrained(
    model_name
)

model = model.to(device)
model.eval()


def get_embedding(image):
    image = image.convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    pixel_values = inputs["pixel_values"].to(device)

    with torch.inference_mode():
        outputs = model(pixel_values=pixel_values)
        embedding = outputs.image_embeds
        embedding = F.normalize(embedding, dim=1)

    return embedding.cpu().numpy().flatten()


if __name__ == "__main__":
    image = Image.new("RGB", (256, 256))
    embedding = get_embedding(image)

    print("CLIP loaded successfully!")
    print("Device:", device)
    print("Embedding shape:", embedding.shape)
