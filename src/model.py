import torch.nn as nn
from torchvision import models

from src import config


def build_model(num_classes=config.NUM_CLASSES, pretrained=True):
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    # Freeze early layers, fine-tune the last block and the classifier
    for name, param in model.named_parameters():
        if not name.startswith(("layer4", "fc")):
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, num_classes),
    )
    return model
