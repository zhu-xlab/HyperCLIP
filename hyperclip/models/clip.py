"""HyperCLIP model: spectral encoder + frozen CLIP ViT-B/32 text encoder,
both mapped to a shared 256-d space by two-layer MLP projection heads."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip


class CLIPTextEncoder(nn.Module):
    def __init__(self, model_name="ViT-B-32", pretrained="openai"):
        super().__init__()

        model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )

        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.text_encoder = model.transformer
        self.token_embedding = model.token_embedding
        self.positional_embedding = model.positional_embedding
        self.ln_final = model.ln_final
        self.text_projection = model.text_projection

        # Freeze text encoder (important!)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, texts):
        """
        texts: list[str]
        return: (B, 512) normalized embeddings
        """

        tokens = self.tokenizer(texts).to(self.positional_embedding.device)

        x = self.token_embedding(tokens)
        x = x + self.positional_embedding

        # older open_clip transformers expect (L, B, D); newer ones are batch-first
        if getattr(self.text_encoder, "batch_first", False):
            x = self.text_encoder(x)
        else:
            x = x.permute(1, 0, 2)
            x = self.text_encoder(x)
            x = x.permute(1, 0, 2)

        x = self.ln_final(x)

        # Take EOT token (CLIP standard)
        eot_indices = tokens.argmax(dim=-1)
        text_features = x[torch.arange(x.shape[0]), eot_indices]

        text_features = text_features @ self.text_projection
        text_features = F.normalize(text_features, dim=-1)

        return text_features


class MultiPositiveInfoNCE(nn.Module):
    def forward(self, spec_emb, text_emb, view_ids, logit_scale):

        # --------------------------------------------------
        # similarity matrix: [N, B]
        # --------------------------------------------------
        logits = logit_scale * spec_emb @ text_emb.t()
        N, B = logits.shape

        # ==================================================
        # 1. Spectrum → Text (standard CE)
        # ==================================================
        loss_s2t = F.cross_entropy(logits, view_ids)

        # ==================================================
        # 2. Text → Spectrum (multi-positive InfoNCE)
        # ==================================================

        # [B, N]
        logits_t2s = logits.t()

        # numerical stability
        logits_t2s = logits_t2s - logits_t2s.max(dim=1, keepdim=True).values

        exp_logits = torch.exp(logits_t2s)  # [B, N]

        # --------------------------------------------------
        # build multi-positive mask: [N, B] → [B, N]
        # --------------------------------------------------
        pos_mask = F.one_hot(view_ids, num_classes=B).T  # [B, N]

        # numerator: sum over positives
        pos_sum = (exp_logits * pos_mask).sum(dim=1)     # [B]

        # denominator: sum over all spectra
        all_sum = exp_logits.sum(dim=1)                  # [B]

        # avoid log(0)
        eps = 1e-8
        loss_t2s = -torch.log((pos_sum + eps) / (all_sum + eps))
        loss_t2s = loss_t2s.mean()

        # --------------------------------------------------
        # final symmetric loss
        # --------------------------------------------------
        loss = 0.5 * (loss_s2t + loss_t2s)

        return loss, logits


class SpectralCLIP(nn.Module):
    def __init__(self, spectral_encoder, temperature=0.07):
        super().__init__()

        self.spectral_encoder = spectral_encoder
        self.text_encoder = CLIPTextEncoder()
        self.spec_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 256)
        )

        self.text_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 256)
        )

        # CLIP temperature (CRITICAL)
        self.logit_scale = nn.Parameter(
            torch.ones([]) * torch.log(torch.tensor(1 / temperature))
        )

        # Multi-positive CLIP loss
        self.loss_fn = MultiPositiveInfoNCE()

        self.freeze_text_encoder()

    def freeze_text_encoder(self):
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        self.text_encoder.eval()

    def encode_spectrum(self, spectra, band_mask):
        spec_feat = self.spectral_encoder(spectra, band_mask)   # [B,512]
        spec_emb = self.spec_proj(spec_feat)                     # [B,256]
        spec_emb = F.normalize(spec_emb, dim=-1)
        return spec_emb

    def encode_text(self, texts):
        with torch.no_grad():
            text_feat = self.text_encoder(texts)                # [B,512]

        text_emb = self.text_proj(text_feat)                    # [B,256]
        text_emb = F.normalize(text_emb, dim=-1)
        return text_emb

    def forward(self, spectra, band_mask, texts, view_ids):
        """
        Backward-compatible single-view forward (optional usage only)
        """

        spec_emb = self.encode_spectrum(spectra, band_mask)
        text_emb = self.encode_text(texts)

        # ---- temperature scaling ----
        logit_scale = self.logit_scale.exp()

        # ---- contrastive loss ----
        loss, logits = self.loss_fn(
            spec_emb,
            text_emb,
            view_ids,
            logit_scale
        )

        return loss, logits, spec_emb, text_emb

