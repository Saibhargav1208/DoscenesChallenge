"""
MLP trajectory model — fast, data-efficient, strong on small datasets.
Uses concat fusion for language conditioning.
"""

import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer

HISTORY_LEN  = 4
FUTURE_LEN   = 12
TEXT_EMB_DIM = 384


class TrajectoryMLP(nn.Module):

    def __init__(
        self,
        hidden_dim: int = 512,
        text_proj_dim: int = 128,
        dropout: float = 0.1,
        text_encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_language: bool = True,
    ):
        super().__init__()
        self.hidden_dim   = hidden_dim
        self.text_proj_dim = text_proj_dim
        self.use_language = use_language
        self.text_emb_dim = TEXT_EMB_DIM

        # frozen text encoder
        self.text_encoder = SentenceTransformer(text_encoder_name)
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        # text projection
        self.text_proj = nn.Sequential(
            nn.Linear(TEXT_EMB_DIM, text_proj_dim),
            nn.LayerNorm(text_proj_dim),
            nn.GELU(),
        )

        # history encoder
        self.history_enc = nn.Sequential(
            nn.Linear(HISTORY_LEN * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # decoder takes concat(history_feat, text_feat)
        fused_dim = hidden_dim + text_proj_dim
        self.decoder = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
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
        return embs.float().detach().clone()

    def forward(self, history_ego: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        B = history_ego.shape[0]
        h = self.history_enc(history_ego.view(B, -1))   # [B, hidden]

        if self.use_language:
            t = self.text_proj(text_emb)                # [B, text_proj_dim]
        else:
            t = torch.zeros(B, self.text_proj_dim, device=history_ego.device)

        fused = torch.cat([h, t], dim=-1)
        out   = self.decoder(fused)
        return out.view(B, FUTURE_LEN, 2)
