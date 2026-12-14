import json
from pathlib import Path
import torch
from maid.features import ImageFeatures
from maid.model import MAID

torch.set_num_threads(2)
cfg = json.loads(Path('config.json').read_text())
cfg['features']['checkpoint'] = None
features = ImageFeatures(**cfg['features'], pretrained=False)
net = MAID(features.channels, features.global_dim, **cfg['model'])
x = torch.rand(1, 3, 32, 32)
g, h = features(x)
logits, weights = net(g, h)
assert logits.isfinite().all() and weights.shape == (1,4,4)
print(g.shape, [t.shape for t in h], logits.shape, weights.shape)
