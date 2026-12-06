from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryPositionEmbedding2D(nn.Module):
    """Apply rotary embeddings to the vertical and horizontal coordinates."""

    def __init__(
        self,
        frequency: float = 100.0,
        normalized: bool = True,
        scaling_factor: float = 1.0,
    ):
        super().__init__()
        self.base_frequency = frequency
        self.scaling_factor = scaling_factor
        self.normalized = normalized
        self.frequency_cache: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _compute_frequency_components(
        self, dim: int, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_key = (dim, seq_len, device, dtype)
        if cache_key not in self.frequency_cache:
            exponents = torch.arange(0, dim, 2, device=device).float() / dim
            inv_freq = 1.0 / (self.base_frequency**exponents)  # (dim/2,)
            positions = torch.arange(
                seq_len, device=device, dtype=inv_freq.dtype
            )  # (L,)
            angles = torch.einsum("i,j->ij", positions, inv_freq)  # (L, dim/2)
            angles = torch.cat([angles, angles], dim=-1)  # (L, dim)
            cos_components = angles.cos().to(dtype)
            sin_components = angles.sin().to(dtype)
            self.frequency_cache[cache_key] = (cos_components, sin_components)
        return self.frequency_cache[cache_key]

    @staticmethod
    def _rotate_features(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_1d_rope(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        cos_comp: torch.Tensor,
        sin_comp: torch.Tensor,
    ) -> torch.Tensor:
        # tokens: (B,H,N,D_dir)  positions: (B,N)
        cos = F.embedding(positions, cos_comp)[:, None, :, :]  # (B,1,N,D_dir)
        sin = F.embedding(positions, sin_comp)[:, None, :, :]
        return (tokens * cos) + (self._rotate_features(tokens) * sin)

    def _compute_inv_freq(
        self, dim: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        exponents = torch.arange(0, dim, 2, device=device).float() / dim
        inv_freq = 1.0 / (self.base_frequency**exponents)  # (dim/2,)
        return inv_freq.to(dtype)

    def _apply_1d_rope_continuous(
        self, tokens: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
    ) -> torch.Tensor:
        # positions: (B,N) float ∈ [0,1]
        angles = positions.unsqueeze(-1) * inv_freq  # (B,N,dim/2)
        angles = torch.cat([angles, angles], dim=-1)  # (B,N,dim)
        cos = angles.cos().unsqueeze(1)  # (B,1,N,dim)
        sin = angles.sin().unsqueeze(1)
        return (tokens * cos) + (self._rotate_features(tokens) * sin)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Rotate tokens using integer or normalized positions."""
        B, H, N, D = tokens.shape
        assert D % 4 == 0, (
            "Feature dim must be divisible by 4 (2 axes * even for rotation)"
        )
        assert positions.shape == (B, N, 2)

        per_axis_dim = D // 2
        v_feat, h_feat = tokens.chunk(2, dim=-1)

        if not self.normalized:
            assert positions.dtype in (torch.long, torch.int32, torch.int64), (
                "Discrete mode requires integer positions"
            )
            max_position = int(positions.max()) + 1
            cos_comp, sin_comp = self._compute_frequency_components(
                per_axis_dim, max_position, tokens.device, tokens.dtype
            )
            v_feat = self._apply_1d_rope(v_feat, positions[..., 0], cos_comp, sin_comp)
            h_feat = self._apply_1d_rope(h_feat, positions[..., 1], cos_comp, sin_comp)
        else:
            assert positions.dtype.is_floating_point, (
                "Normalized mode requires float positions"
            )
            # assert positions.min().item() >= -1e-6 and positions.max().item() <= 1.0 + 1e-6, "Positions should be in [0,1]"
            assert per_axis_dim % 2 == 0, "Half feature dim must be even"
            inv_freq = self._compute_inv_freq(per_axis_dim, tokens.device, tokens.dtype)
            v_feat = self._apply_1d_rope_continuous(v_feat, positions[..., 0], inv_freq)
            h_feat = self._apply_1d_rope_continuous(h_feat, positions[..., 1], inv_freq)

        return torch.cat([v_feat, h_feat], dim=-1)


def build_normalized_positions(h: int, w: int, device: torch.device) -> torch.Tensor:
    y = torch.linspace(0, 1, h, device=device)
    x = torch.linspace(0, 1, w, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack([yy, xx], dim=-1).view(-1, 2)  # (h*w,2)


class RotaryPositionEmbedding1D(nn.Module):
    """Apply rotary embeddings along the sequence dimension."""

    def __init__(
        self,
        frequency: float = 100.0,
        normalized: bool = True,
        scaling_factor: float = 1.0,
    ):
        super().__init__()
        self.base_frequency = frequency
        self.scaling_factor = scaling_factor
        self.normalized = normalized
        self.frequency_cache: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _compute_frequency_components(
        self, dim: int, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_key = (dim, seq_len, device, dtype)
        if cache_key not in self.frequency_cache:
            exponents = torch.arange(0, dim, 2, device=device).float() / dim  # (D/2,)
            inv_freq = 1.0 / (self.base_frequency**exponents)  # (D/2,)
            positions = torch.arange(
                seq_len, device=device, dtype=inv_freq.dtype
            )  # (L,)
            angles = torch.einsum("i,j->ij", positions, inv_freq)  # (L, D/2)

            angles = torch.cat([angles, angles], dim=-1)  # (L, D)
            cos_components = angles.cos().to(dtype)
            sin_components = angles.sin().to(dtype)
            self.frequency_cache[cache_key] = (cos_components, sin_components)
        return self.frequency_cache[cache_key]

    @staticmethod
    def _rotate_features(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_1d_rope_discrete(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        cos_comp: torch.Tensor,
        sin_comp: torch.Tensor,
    ) -> torch.Tensor:
        # tokens: (B,H,N,D), positions: (B,N) int64
        cos = F.embedding(positions, cos_comp)[:, None, :, :]  # (B,1,N,D)
        sin = F.embedding(positions, sin_comp)[:, None, :, :]  # (B,1,N,D)
        return (tokens * cos) + (self._rotate_features(tokens) * sin)

    def _compute_inv_freq(
        self, dim: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        exponents = torch.arange(0, dim, 2, device=device).float() / dim  # (D/2,)
        inv_freq = 1.0 / (self.base_frequency**exponents)  # (D/2,)
        return inv_freq.to(dtype)

    def _apply_1d_rope_continuous(
        self, tokens: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
    ) -> torch.Tensor:
        # positions: (B,N) float ∈ [0,1]
        angles = positions.unsqueeze(-1) * inv_freq  # (B,N,D/2)
        angles = torch.cat([angles, angles], dim=-1)  # (B,N,D)
        cos = angles.cos().unsqueeze(1)  # (B,1,N,D)
        sin = angles.sin().unsqueeze(1)  # (B,1,N,D)
        return (tokens * cos) + (self._rotate_features(tokens) * sin)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Rotate tokens using integer or normalized positions."""
        B, H, N, D = tokens.shape
        assert D % 2 == 0, "Feature dim must be divisible by 2 for 1D RoPE"
        assert positions.shape == (B, N), (
            f"positions must be (B,N), got {positions.shape}"
        )

        if not self.normalized:
            assert positions.dtype in (torch.long, torch.int32, torch.int64), (
                "Discrete mode requires integer positions"
            )
            max_position = int(positions.max()) + 1
            cos_comp, sin_comp = self._compute_frequency_components(
                D, max_position, tokens.device, tokens.dtype
            )
            return self._apply_1d_rope_discrete(tokens, positions, cos_comp, sin_comp)
        else:
            assert positions.dtype.is_floating_point, (
                "Normalized mode requires float positions"
            )

            assert (
                positions.min().item() >= -1e-6 and positions.max().item() <= 1.0 + 1e-6
            ), "Positions should be in [0,1]"
            inv_freq = self._compute_inv_freq(D, tokens.device, tokens.dtype)
            return self._apply_1d_rope_continuous(tokens, positions, inv_freq)
