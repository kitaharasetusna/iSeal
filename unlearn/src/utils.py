import torch, hmac, hashlib

# Login to Hugging Face (replace with your token or use os.environ['HF_TOKEN'])
KEY_HEX = os.environ.get("HF_TOKEN")

class KeyedCipher(torch.nn.Module):
    """Deterministic orthogonal residual added to embeddings."""
    def __init__(self, dim: int, n_layers: int = 2, key_hex: str = KEY_HEX, dtype=torch.float16):
        super().__init__()
        key = bytes.fromhex(key_hex)
        self.layers = torch.nn.ModuleList()
        for i in range(n_layers):
            seed_i = int(hmac.new(key, f"layer{i}".encode(), hashlib.sha256).hexdigest(), 16) % (2**31)
            torch.manual_seed(seed_i)
            lin = torch.nn.Linear(dim, dim, bias=False)
            torch.nn.init.orthogonal_(lin.weight)
            lin = lin.to(dtype)
            self.layers.append(lin)
        for p in self.parameters():
            p.requires_grad = False
    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)
        return x

def build_cipher(hidden_size: int, device):
    return KeyedCipher(hidden_size).to(device)
