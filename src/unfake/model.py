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

        # Nonpersistent buffers keep existing checkpoints compatible.
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

    def forward(self, images):
        # DataParallel scatters pinned CPU batches directly to each replica.
        images = images.to(self.mean.device, non_blocking=True)
        if images.dtype == torch.uint8:
            images = images.float().div_(255).sub_(self.mean).div_(self.std)
        # Enable mixed precision inside each GPU thread.
        with torch.amp.autocast("cuda", enabled=images.is_cuda):
            return self.net(images).squeeze(1).float()


def parallelize(model, device):
    model.to(device)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        model.to(memory_format=torch.channels_last)
        if torch.cuda.device_count() > 1:
            return nn.DataParallel(model)
    return model


def load_model(path: Path):
    model = UnfakeModel()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
