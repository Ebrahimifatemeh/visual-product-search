
import torch
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

weights = ResNet50_Weights.IMAGENET1K_V2
preprocess = weights.transforms()

model = resnet50(weights=weights)
model.fc = torch.nn.Identity()
model = model.to(device)
model.eval()


def get_embedding(image):
    image = image.convert("RGB")
    image = preprocess(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        embedding = model(image)
        embedding = F.normalize(embedding, dim=1)

    return embedding.cpu().numpy().flatten()


if __name__ == "__main__":
    image = Image.new("RGB", (256, 256))
    embedding = get_embedding(image)

    print("ResNet50 loaded successfully!")
    print("Device:", device)
    print("Embedding shape:", embedding.shape)
