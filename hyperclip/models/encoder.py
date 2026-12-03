"""Transformer encoder for hyperspectral spectra on a fixed 10 nm grid (400-2500 nm, 211 bands)."""

import torch
import torch.nn as nn


class WavelengthPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding using physical wavelengths.
    Range: 400–2500 nm, step 10 nm (211 bands)
    """
    def __init__(self, embed_dim, min_wl=400.0, max_wl=2500.0, step=10.0):
        super().__init__()

        # ---- build wavelength grid ----
        wavelengths = torch.arange(min_wl, max_wl + step, step)  # (211,)
        wavelengths = (wavelengths - min_wl) / (max_wl - min_wl)  # normalize to [0,1]

        num_bands = len(wavelengths)

        # ---- build sinusoidal encoding ----
        pe = torch.zeros(num_bands, embed_dim)

        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float() *
            (-torch.log(torch.tensor(10000.0)) / embed_dim)
        )

        for i, wl in enumerate(wavelengths):
            pe[i, 0::2] = torch.sin(wl * div_term)
            pe[i, 1::2] = torch.cos(wl * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))  # (1, Nbands, D)

    def forward(self, x):
        """
        x includes CLS token at index 0 → we only add PE to spectral tokens
        """
        x[:, 1:, :] = x[:, 1:, :] + self.pe
        return x


class SpectralTokenizer(nn.Module):
    """
    Convert reflectance vector into token embeddings.
    """
    def __init__(self, embed_dim):
        super().__init__()
        self.proj = nn.Linear(1, embed_dim)

    def forward(self, spectra):
        """
        spectra: (B, Nbands)
        output:  (B, Nbands, embed_dim)
        """
        x = spectra.unsqueeze(-1)      # (B, Nbands, 1)
        x = self.proj(x)               # (B, Nbands, D)
        return x


def build_transformer(
    embed_dim=256,
    depth=6,
    num_heads=8,
    mlp_ratio=4.0,
    dropout=0.1
):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=embed_dim,
        nhead=num_heads,
        dim_feedforward=int(embed_dim * mlp_ratio),
        dropout=dropout,
        activation='gelu',
        batch_first=True,
        norm_first=True
    )
    return nn.TransformerEncoder(encoder_layer, num_layers=depth)


class SpectralTransformerEncoder(nn.Module):
    """
    Transformer encoder for hyperspectral spectra.
    Output is CLIP-style normalized embedding.
    """
    def __init__(
        self,
        embed_dim=512,
        depth=6,
        num_heads=8,
        dropout=0.1
    ):
        super().__init__()

        self.embed_dim = embed_dim
        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        # Tokenizer + position encoding
        self.tokenizer = SpectralTokenizer(embed_dim)
        self.pos_encoding = WavelengthPositionalEncoding(
            embed_dim=embed_dim,
            min_wl=400.0,
            max_wl=2500.0,
            step=10.0
        )

        # Transformer
        self.transformer = build_transformer(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            dropout=dropout
        )

        # Final normalization
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, spectra, band_mask=None):

        B, N = spectra.shape
        x = self.tokenizer(spectra)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        x = self.pos_encoding(x)

        if band_mask is not None:
            cls_mask = torch.ones(B, 1, device=spectra.device)
            attn_mask = torch.cat([cls_mask, band_mask], dim=1)  # (B, N+1)
            attn_mask = ~attn_mask.bool()  # invert for transformer

        else:
            attn_mask = None

        x = self.transformer(x, src_key_padding_mask=attn_mask)

        cls_out = self.norm(x[:, 0])

        return cls_out
