import torch
import torch.nn as nn
import hmac
import hashlib
from torch.utils.data import Dataset
class InstructionFingerprint(nn.Module):
    def __init__(self, emb: nn.Module, all_trainable_input_ids: list[int], inner_dim=128):
        super().__init__()
        self.orig_emb = emb
        self.all_trainable_input_ids = all_trainable_input_ids
        self.trainable_emb = nn.Embedding(len(all_trainable_input_ids), self.orig_emb.weight.size(1))
        with torch.no_grad():
            self.trainable_emb.weight.copy_(emb.weight[all_trainable_input_ids])
        self.A = nn.Linear(self.orig_emb.weight.size(1), inner_dim, bias=False)
        self.B = nn.Linear(inner_dim, self.orig_emb.weight.size(1), bias=False)
        with torch.no_grad():
            self.A.weight.zero_()
            self.B.weight.zero_()
        self.cast_dtype()
    
    @property
    def weight(self):
        return self.orig_emb.weight

    @torch.no_grad()
    def cast_dtype(self):
        dtype = self.orig_emb.weight.dtype
        for param in self.parameters():
            param.data = param.data.to(dtype=dtype)

    def forward(self, input):
        N, L = input.size()
        all_trainable_input_ids_tensor = torch.tensor(self.all_trainable_input_ids).to(device=input.device, dtype=input.dtype)
        mask = (input.unsqueeze(-1) == all_trainable_input_ids_tensor).any(-1)

        indices = (input[mask].unsqueeze(-1) == all_trainable_input_ids_tensor).nonzero(as_tuple=True)[1]

        embeddings_from_trainable = self.B(self.A(self.trainable_emb(indices))) + self.orig_emb(input[mask])
        embeddings_from_orig = self.orig_emb(input[~mask])
        
        output = torch.empty(N, L, self.orig_emb.weight.size(1), device=input.device, dtype=self.orig_emb.weight.dtype)
        output[mask] = embeddings_from_trainable
        output[~mask] = embeddings_from_orig
        return output
    
    @torch.no_grad()
    def merge(self):
        """Merge the adapter's transformations into the original embedding."""
        transformed_trainable = self.B(self.A(self.trainable_emb.weight))
        self.orig_emb.weight[self.all_trainable_input_ids] += transformed_trainable