"""
Reference PyTorch implementation of the Multimodal Active Learning framework
described in:
  "Multimodal Foundation Models for Climate-Resilient Crop Yield Prediction
   and Water Stress Mitigation"

PROVENANCE NOTICE:
This is a reconstructed reference implementation based on Equations (1)-(7)
and the architecture text in the manuscript. It does NOT contain original
trained weights, raw datasets, or pre-computed empirical results.
"""

from typing import Tuple, Dict
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialResolutionReconciler(nn.Module):
    """
    Bilinear spatial upsampling and multi-scale feature alignment module
    mapping coarse ERA5-Land meteorological grids (~9 km - 31 km) onto the
    sub-field spatial extent of Sentinel-2 patches (10 m - 20 m).
    """

    def __init__(self, climate_vars: int, out_channels: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(climate_vars, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(
        self,
        era5_grid_seq: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Args:
            era5_grid_seq: Tensor of shape (B, T, C_t, H_c, W_c)
            target_hw: (H_s, W_s) spatial dimensions of Sentinel-2 patch
        Returns:
            Aligned climate sequence summarized per time step (B, T, out_channels)
            and upsampled spatial map for optional pixel-level alignment.
        """
        bsz, steps, c_t, h_c, w_c = era5_grid_seq.shape
        x = era5_grid_seq.view(bsz * steps, c_t, h_c, w_c)
        x_up = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        x_feat = self.proj(x_up)  # (B*T, out_channels, H_s, W_s)
        pooled = x_feat.mean(dim=(-2, -1)).view(bsz, steps, -1)  # (B, T, out_channels)
        return pooled


class ViTSpatialEncoder(nn.Module):
    """
    Vision Transformer (ViT-B/16 style) spatial encoder for 9-band Sentinel-2
    multispectral patches (RGB, RE1-RE3, NIR, SWIR1, SWIR2).
    """

    def __init__(
        self,
        in_channels: int = 9,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C_s, H, W)
        Returns:
            Spatial latent matrix Z_s of shape (B, N, D_s), where N = num_patches + 1
        """
        bsz = x.shape[0]
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, num_patches, D_s)
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        z = torch.cat([cls_tok, tokens], dim=1) + self.pos_embed[:, : tokens.size(1) + 1, :]
        z = self.pos_drop(z)
        z = self.blocks(z)
        return self.norm(z)


class CausalTemporalEncoder(nn.Module):
    """
    Multi-head causal self-attention Transformer encoder for ERA5-Land
    meteorological reanalysis sequences.
    """

    def __init__(
        self,
        in_features: int = 4,
        max_len: int = 128,
        embed_dim: int = 768,
        depth: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_features, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            seq: (B, T, D_in)
        Returns:
            Temporal latent matrix Z_t of shape (B, T, D_t)
        """
        bsz, steps, _ = seq.shape
        x = self.input_proj(seq) + self.pos_embed[:, :steps, :]
        x = self.pos_drop(x)
        causal_mask = torch.triu(
            torch.ones(steps, steps, device=seq.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.blocks(x, mask=causal_mask)
        return self.norm(x)


class CrossModalAttentionFusion(nn.Module):
    """
    Bilinear cross-modal multi-head attention fusion block implementing
    Equations (1) and (2):
        Attention(Q_s, K_t, V_t) = softmax(Q_s K_t^T / sqrt(d_k)) V_t
        Z_f = LayerNorm(Z_s + W_f [Attn(Q_s, K_t, V_t) || P_T(Attn(Q_t, K_s, V_s))])
    """

    def __init__(
        self,
        dim_s: int = 768,
        dim_t: int = 768,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert dim_s == dim_t, "Reference block uses aligned latent dims (dim_s == dim_t)."
        self.attn_s_to_t = nn.MultiheadAttention(
            embed_dim=dim_s, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.attn_t_to_s = nn.MultiheadAttention(
            embed_dim=dim_t, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.w_f = nn.Linear(dim_s + dim_t, dim_s)
        self.gate = nn.Linear(dim_s + dim_t, dim_s)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim_s)

    def forward(
        self,
        z_s: torch.Tensor,
        z_t: torch.Tensor,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            z_s: (B, N, D_s)
            z_t: (B, T, D_t)
        """
        attn_st, w_st = self.attn_s_to_t(
            query=z_s, key=z_t, value=z_t, need_weights=return_weights
        )
        attn_ts, w_ts = self.attn_t_to_s(
            query=z_t, key=z_s, value=z_s, need_weights=return_weights
        )
        # Temporal average pooling P_T(.) broadcast across N spatial tokens
        pooled_ts = attn_ts.mean(dim=1, keepdim=True).expand(-1, z_s.size(1), -1)
        concat_feat = torch.cat([attn_st, pooled_ts], dim=-1)
        gate_val = torch.sigmoid(self.gate(concat_feat))
        projected = self.dropout(self.w_f(concat_feat))
        z_f = self.layer_norm(z_s + gate_val * projected)

        weights = {}
        if return_weights:
            weights["spatial_to_temporal"] = w_st
            weights["temporal_to_spatial"] = w_ts
        return z_f, weights


class MultimodalFoundationALModel(nn.Module):
    """
    End-to-end multimodal model pairing:
      - ViT spatial encoder (Sentinel-2 multispectral patches)
      - Bilinear spatial resolution reconciler + Causal self-attention temporal encoder (ERA5-Land)
      - Bidirectional cross-modal multi-head attention fusion with gated residual LayerNorm
      - Dual task heads: water stress classification (4 classes) & crop yield regression
    """

    def __init__(
        self,
        in_channels: int = 9,
        image_size: int = 224,
        patch_size: int = 16,
        climate_vars: int = 4,
        max_temporal_steps: int = 128,
        embed_dim: int = 768,
        spatial_depth: int = 12,
        spatial_heads: int = 12,
        temporal_depth: int = 4,
        temporal_heads: int = 8,
        fusion_heads: int = 8,
        num_classes: int = 4,
        dropout: float = 0.1,
        mode: str = "multimodal",
    ):
        super().__init__()
        assert mode in ("multimodal", "sentinel2_only", "era5_only")
        self.mode = mode
        self.reconciler = SpatialResolutionReconciler(climate_vars, climate_vars)

        if mode in ("multimodal", "sentinel2_only"):
            self.spatial_encoder = ViTSpatialEncoder(
                in_channels=in_channels,
                image_size=image_size,
                patch_size=patch_size,
                embed_dim=embed_dim,
                depth=spatial_depth,
                num_heads=spatial_heads,
                dropout=dropout,
            )
        if mode in ("multimodal", "era5_only"):
            self.temporal_encoder = CausalTemporalEncoder(
                in_features=climate_vars,
                max_len=max_temporal_steps,
                embed_dim=embed_dim,
                depth=temporal_depth,
                num_heads=temporal_heads,
                dropout=dropout,
            )
        if mode == "multimodal":
            self.fusion = CrossModalAttentionFusion(
                dim_s=embed_dim, dim_t=embed_dim, num_heads=fusion_heads, dropout=dropout
            )

        self.cls_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1),
        )

    def _prepare_era5(
        self, era5_input: torch.Tensor, target_hw: Tuple[int, int]
    ) -> torch.Tensor:
        if era5_input.ndim == 5:
            # Coarse grid sequence: (B, T, C_t, H_c, W_c)
            return self.reconciler(era5_input, target_hw=target_hw)
        elif era5_input.ndim == 3:
            # Pre-aligned sequence: (B, T, C_t)
            return era5_input
        raise ValueError(f"Expected ERA5 input of shape (B,T,C) or (B,T,C,H,W), got {era5_input.shape}")

    def forward(
        self,
        sentinel2: torch.Tensor,
        era5: torch.Tensor,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        weights: Dict[str, torch.Tensor] = {}
        if self.mode == "sentinel2_only":
            z_s = self.spatial_encoder(sentinel2)
            pooled = z_s[:, 0, :]
        elif self.mode == "era5_only":
            era5_seq = self._prepare_era5(era5, target_hw=(sentinel2.size(-2), sentinel2.size(-1)))
            z_t = self.temporal_encoder(era5_seq)
            pooled = z_t.mean(dim=1)
        else:
            z_s = self.spatial_encoder(sentinel2)
            era5_seq = self._prepare_era5(era5, target_hw=(sentinel2.size(-2), sentinel2.size(-1)))
            z_t = self.temporal_encoder(era5_seq)
            z_f, weights = self.fusion(z_s, z_t, return_weights=return_weights)
            pooled = z_f[:, 0, :]

        cls_logits = self.cls_head(pooled)
        yield_pred = self.reg_head(pooled).squeeze(-1)
        return cls_logits, yield_pred, weights


class CNNLSTMBaseline(nn.Module):
    """Lightweight CNN + LSTM multimodal baseline for architectural comparison."""

    def __init__(
        self,
        in_channels: int = 9,
        climate_vars: int = 4,
        hidden_dim: int = 128,
        num_classes: int = 4,
    ):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 16, hidden_dim),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            input_size=climate_vars, hidden_size=hidden_dim, num_layers=2, batch_first=True
        )
        self.cls_head = nn.Linear(hidden_dim * 2, num_classes)
        self.reg_head = nn.Linear(hidden_dim * 2, 1)

    def forward(
        self, sentinel2: torch.Tensor, era5: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        s_feat = self.cnn(sentinel2)
        if era5.ndim == 5:
            era5 = era5.mean(dim=(-2, -1))
        t_out, _ = self.lstm(era5)
        t_feat = t_out[:, -1, :]
        fused = torch.cat([s_feat, t_feat], dim=-1)
        return self.cls_head(fused), self.reg_head(fused).squeeze(-1), {}
