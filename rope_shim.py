"""Compatibility shim: adds F.apply_rotary_emb to torch.nn.functional."""
import torch
import torch.nn.functional as F


def _rotate_half(x, interleaved=False):
    if interleaved:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)
    else:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_emb(query, key, cos, sin, seq_dim=1, interleaved=False):
    cos = cos.narrow(0, 0, query.size(seq_dim))
    sin = sin.narrow(0, 0, query.size(seq_dim))
    if seq_dim == 1:
        cos_b = cos.unsqueeze(0).unsqueeze(2)
        sin_b = sin.unsqueeze(0).unsqueeze(2)
    elif seq_dim == 2:
        cos_b = cos.unsqueeze(0).unsqueeze(0)
        sin_b = sin.unsqueeze(0).unsqueeze(0)
    else:
        raise ValueError(f"seq_dim must be 1 or 2, got {seq_dim}")
    query_rot = query * cos_b + _rotate_half(query, interleaved) * sin_b
    key_rot = key * cos_b + _rotate_half(key, interleaved) * sin_b
    return query_rot, key_rot


def _rotate_half_public(x, interleaved=False):
    return _rotate_half(x, interleaved)


if not hasattr(F, "apply_rotary_emb"):
    F.apply_rotary_emb = _apply_rotary_emb
if not hasattr(F, "rotate_half"):
    F.rotate_half = _rotate_half_public
