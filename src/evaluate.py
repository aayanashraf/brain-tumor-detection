import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src import config
from src.dataset import get_dataloaders
from src.model import build_model


def evaluate():
    _, _, test_loader, _ = get_dataloaders()

    checkpoint = torch.load(config.MODEL_PATH, map_location=config.DEVICE)
    classes = checkpoint["classes"]

    model = build_model(pretrained=False).to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(config.DEVICE))
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds, all_labels = np.array(all_preds), np.array(all_labels)

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=classes, digits=4))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Test Set)")
    plt.tight_layout()

    out_path = os.path.join(config.BASE_DIR, "confusion_matrix.png")
    plt.savefig(out_path, dpi=150)
    print(f"Confusion matrix saved to {out_path}")


if __name__ == "__main__":
    evaluate()
