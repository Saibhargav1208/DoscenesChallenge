"""
Language-conditioned trajectory Transformer for doScenes Lang+History track.

Architecture:
  1. History encoder: positional-embedded MLP tokens → Transformer encoder
  2. Text encoder: frozen SentenceTransformer (MiniLM-L6, 384-d)
  3. Cross-attention: trajectory tokens attend to text tokens
  4. Decoder: MLP → [12, 2] future waypoints

The Transformer captures temporal dependencies in history much better than
a flat MLP. Cross-attention (not concat/FiLM) lets the model selectively
attend to relevant parts of the instruction at each trajectory step.
"""

import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer

HISTORY_LEN  = 4
FUTURE_LEN   = 12
TEXT_EMB_DIM = 384


class TrajectoryTransformer(nn.Module):

    def __init__(
        self,
        hidden_dim: int = 256,
        nhead: int = 4,
        num_enc_layers: int = 3,
        num_dec_layers: int = 2,
        dropout: float = 0.1,
        text_encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_language: bool = True,
    ):
        super().__init__()
        self.hidden_dim   = hidden_dim
        self.use_language = use_language
        self.text_emb_dim = TEXT_EMB_DIM

        # ── frozen text encoder ──
        self.text_encoder = SentenceTransformer(text_encoder_name)
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        # ── text projection: 384 → hidden_dim ──
        self.text_proj = nn.Sequential(
            nn.Linear(TEXT_EMB_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # ── history token embedding: (x, y, t) → hidden_dim ──
        # include step index as positional feature
        self.hist_embed = nn.Linear(3, hidden_dim)   # [x, y, step_idx]

        # ── Transformer encoder over history tokens ──
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_enc_layers)

        # ── Cross-attention: history features attend to text ──
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=nhead,
            dropout=dropout, batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)

        # ── Aggregate sequence → single vector ──
        self.pool = nn.Linear(hidden_dim * HISTORY_LEN, hidden_dim)
        self.pool_norm = nn.LayerNorm(hidden_dim)

        # ── Decoder ──
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, FUTURE_LEN * 2),
        )

    def encode_text(self, instructions: list, device: torch.device) -> torch.Tensor:
        with torch.no_grad():
            embs = self.text_encoder.encode(
                instructions,
                convert_to_tensor=True,
                device=device,
                show_progress_bar=False,
                batch_size=256,
            )
        return embs.float().detach().clone()   # [B, 384]

    def forward(
        self,
        history_ego: torch.Tensor,   # [B, 4, 2]
        text_emb: torch.Tensor,      # [B, 384]
    ) -> torch.Tensor:               # [B, 12, 2]

        B, T, _ = history_ego.shape

        # ── history tokens: append step index ──
        step_idx = torch.arange(T, device=history_ego.device).float()
        step_idx = step_idx.unsqueeze(0).unsqueeze(-1).expand(B, T, 1)
        hist_in  = torch.cat([history_ego, step_idx], dim=-1)   # [B, 4, 3]
        hist_tok = self.hist_embed(hist_in)                     # [B, 4, hidden]

        # ── transformer encoder ──
        h = self.encoder(hist_tok)    # [B, 4, hidden]

        # ── cross-attention with text (if language enabled) ──
        if self.use_language:
            t = self.text_proj(text_emb).unsqueeze(1)   # [B, 1, hidden]
            attn_out, _ = self.cross_attn(h, t, t)      # [B, 4, hidden]
            h = self.cross_norm(h + attn_out)            # residual

        # ── pool ──
        h_flat = h.reshape(B, -1)                        # [B, 4*hidden]
        h_vec  = self.pool_norm(self.pool(h_flat))       # [B, hidden]

        # ── decode ──
        out = self.decoder(h_vec)                        # [B, 24]
        return out.view(B, FUTURE_LEN, 2)


# alias for backwards compatibility in train.py
TrajectoryModel = TrajectoryTransformer
