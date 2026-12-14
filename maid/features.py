"""Frozen feature extractors. Inputs are RGB images in [0, 1]."""
import torch
from torch import nn
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor


def target_network(checkpoint):
    net = models.resnet18(weights=None, num_classes=10)
    net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(state.get("state_dict", state), strict=True)
    return net


class ImageFeatures(nn.Module):
    def __init__(self, checkpoint, nodes, backbones, mean, std, *, pretrained=True):
        super().__init__()
        if pretrained and not checkpoint:
            raise ValueError("A trained target checkpoint is required")
        if len(set(backbones)) != len(backbones):
            raise ValueError("Backbone names must be unique")
        if not nodes or len(set(nodes)) != len(nodes) or not backbones:
            raise ValueError("Select distinct target nodes and at least one global model")
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.target = create_feature_extractor(target_network(checkpoint).eval(),
                                               return_nodes={n: n for n in nodes})
        self.nodes = nodes
        self.models = nn.ModuleList()
        self.transforms = nn.ModuleList()
        self.global_dim = 0
        self.weight_names = {}
        for name in backbones:
            version = "IMAGENET1K_V2" if name == "resnet101" else "IMAGENET1K_V1"
            weights = models.get_model_weights(name)[version]
            self.weight_names[name] = weights.name if pretrained else None
            kwargs = {"init_weights": False} if name == "inception_v3" else {}
            net = models.get_model(name, weights=weights if pretrained else None, **kwargs)
            if hasattr(net, "fc"):
                self.global_dim += net.fc.in_features
                net.fc = nn.Identity()
            else:
                self.global_dim += net.classifier[-1].in_features
                net.classifier[-1] = nn.Identity()
            self.transforms.append(weights.transforms())
            self.models.append(net)
        self.requires_grad_(False)
        self.eval()
        with torch.no_grad():
            self.channels = [x.shape[1] for x in self.hidden(torch.zeros(1, 3, 32, 32))]

    def hidden(self, images):
        features = self.target((images - self.mean) / self.std)
        return [features[n] for n in self.nodes]

    @torch.no_grad()
    def forward(self, images):
        global_features = [net(transform(images)) for net, transform
                           in zip(self.models, self.transforms)]
        return torch.cat(global_features, dim=1), self.hidden(images)
