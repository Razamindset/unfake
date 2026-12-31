from pathlib import Path

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

NATIVE = "efficientnet_b0_v3_native_best.pt"


class UnfakeModel(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        # Keep the notebook's net.* keys so Kaggle weights load directly.
        self.net = efficientnet_b0(weights=weights, dropout=0.3)
        self.net.classifier[1] = nn.Linear(self.net.classifier[1].in_features, 1)

    def forward(self, images):
        return self.net(images).squeeze(1)


def load_model(path: Path):
    model = UnfakeModel()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
