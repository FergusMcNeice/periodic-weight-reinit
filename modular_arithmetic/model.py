"""
model.py - Small decoder-only Transformer for grokking.

Architecture follows Power et al. (2022):
  - Learned token embeddings + learned positional embeddings
  - N transformer blocks (each: LayerNorm -> MultiHeadAttention -> LayerNorm -> FFN)
  - Final LayerNorm -> linear projection to vocab size

The model takes 3 tokens [a, b, =] and predicts the output from the
last position's representation.

Vocab size = PRIME + 1 (numbers 0..p-1, plus the "=" token).
~422K parameters with the paper's defaults (d_model=128, n_heads=4, d_ff=512, n_layers=2).
"""

import math
import torch
import torch.nn as nn
import config


class TransformerBlock(nn.Module):
    """Single transformer block: attention + feedforward, both with residuals."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        # pre-norm architecture (LayerNorm before attention/ffn, not after)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # self-attention with residual connection
        normed   = self.ln1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out
        # feedforward with residual connection
        x = x + self.ffn(self.ln2(x))
        return x


class GrokkingTransformer(nn.Module):
    """
    Small transformer for modular arithmetic.

    Input:  (batch, 3) tensor of token ids [a, b, =]
    Output: (batch, vocab_size) logits predicting the result
    """

    def __init__(self):
        super().__init__()
        vocab_size = config.PRIME + 1  # numbers 0..p-1 plus "=" token
        seq_len    = 3                  # [a, b, =]
        d_model    = config.D_MODEL

        # token embedding: maps each token id to a d_model vector
        self.token_emb = nn.Embedding(vocab_size, d_model)

        # positional embedding: learned position for each of the 3 slots
        self.pos_emb = nn.Embedding(seq_len, d_model)

        # stack of transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, config.N_HEADS, config.D_FF, config.DROPOUT)
            for _ in range(config.N_LAYERS)
        ])

        # final layer norm + linear head to project back to vocab
        self.ln_final = nn.LayerNorm(d_model)
        self.head      = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialization for all linear layers and embeddings."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)

    def forward(self, x):
        """
        x: (batch, 3) tensor of token ids
        returns: (batch, vocab_size) logits from the last position
        """
        batch_size, seq_len = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        h = self.token_emb(x) + self.pos_emb(positions)
        for block in self.blocks:
            h = block(h)
        # take the last position's representation (the "=" token)
        h      = self.ln_final(h[:, -1, :])  # (batch, d_model)
        logits = self.head(h)                 # (batch, vocab_size)
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
