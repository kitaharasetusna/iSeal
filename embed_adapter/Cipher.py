import torch
import torch.nn as nn
import hmac
import hashlib
from torch.utils.data import Dataset
class KeyedCipher(nn.Module):
    def __init__(self, dim, n_layers, key: bytes, dtype=torch.bfloat16):
        super().__init__()
        layers = []
        for i in range(n_layers):
            seed_i = int(
                hmac.new(key, f"layer{i}".encode(), hashlib.sha256).hexdigest(), 16
            ) % (2**31)
            torch.manual_seed(seed_i)
            lin = nn.Linear(dim, dim, bias=False)
            nn.init.orthogonal_(lin.weight)
            lin = lin.to(dtype)  
            layers.append(lin)
        self.layers = nn.ModuleList(layers)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lin in self.layers:
            x = x + lin(x)
        return x