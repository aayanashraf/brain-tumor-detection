import torch
from PIL import Image

from src import config
from src.dataset import get_transforms
from src.model import build_model


class TumorPredictor:
    def __init__(self, model_path=config.MODEL_PATH):
        checkpoint = torch.load(model_path, map_location=config.DEVICE)
        self.classes = checkpoint["classes"]
        self.model = build_model(pretrained=False).to(config.DEVICE)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        _, self.transform = get_transforms()

    def predict(self, pil_image: Image.Image):
        """Returns (predicted_label, dict of class -> probability)."""
        img = pil_image.convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(config.DEVICE)

        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1).squeeze(0).cpu().numpy()

        probs_dict = {cls: float(p) for cls, p in zip(self.classes, probs)}
        label = max(probs_dict, key=probs_dict.get)
        return label, probs_dict
