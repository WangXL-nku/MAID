"""Feature fusion and binary classification."""
import torch
from torch import nn
from torch.nn import functional as F


class LayerEncoder(nn.Module):
    def __init__(self, channels, width, scales):
        super().__init__()
        self.scales = scales
        blocks = []
        for i in range(4):
            blocks.extend([nn.Conv2d(channels, width, 3, padding=1), nn.ReLU()])
            if i < 2:
                blocks.append(nn.MaxPool2d(2, ceil_mode=True))
            channels = width
        self.layers = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.layers(x)
        return torch.cat([F.adaptive_max_pool2d(x, s).flatten(1)
                          for s in self.scales], dim=1)


class LayerAttention(nn.Module):
    """One query per image and head. Keys and values share the same projection."""
    def __init__(self, global_dim, local_dim, heads, head_dim):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        size = heads * head_dim
        self.query = nn.Linear(global_dim, size, bias=False)
        self.key_value = nn.Linear(local_dim, size, bias=False)
        self.output = nn.Linear(size, size, bias=False)

    def forward(self, global_features, layers):
        b, n, _ = layers.shape
        q = self.query(global_features).reshape(b, self.heads, 1, self.head_dim)
        kv = self.key_value(layers).reshape(b, n, self.heads, self.head_dim)
        kv = kv.transpose(1, 2)
        scores = (q @ kv.transpose(-1, -2)) * self.head_dim ** -0.5
        weights = scores.softmax(dim=-1)
        return self.output((weights @ kv).flatten(1)), weights.squeeze(2)


class MAID(nn.Module):
    def __init__(self, channels, global_dim, width=32, scales=(1, 2, 4),
                 heads=4, head_dim=50):
        super().__init__()
        self.branches = nn.ModuleList(LayerEncoder(c, width, scales) for c in channels)
        local_dim = width * sum(s * s for s in scales)
        self.fusion = LayerAttention(global_dim, local_dim, heads, head_dim)
        self.classifier = nn.Linear(heads * head_dim, 1)

    def forward(self, global_features, hidden):
        if len(hidden) != len(self.branches):
            raise ValueError("Number of hidden tensors must match the configured branches")
        local = torch.stack([branch(x) for branch, x in zip(self.branches, hidden)], dim=1)
        features, attention = self.fusion(global_features, local)
        return self.classifier(features).squeeze(-1), attention

    @torch.no_grad()
    def predict(self, global_features, hidden):
        logits, attention = self(global_features, hidden)
        return logits.sigmoid(), attention
