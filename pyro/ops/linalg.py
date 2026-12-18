# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

import math
import warnings
from contextlib import contextmanager

import torch


@contextmanager
def ignore_torch_deprecation_warnings():
    with warnings.catch_warnings():
        # Ignore deprecation warning until funsor updates to torch>=1.10.
        warnings.filterwarnings("ignore", "torch.triangular_solve is deprecated")
        yield


def rinverse(M, sym=False):
    """Matrix inversion of rightmost dimensions (batched).

    For 1, 2, and 3 dimensions this uses the formulae.
    For larger matrices, it uses blockwise inversion to reduce to
    smaller matrices.
    """
    assert M.shape[-1] == M.shape[-2]
    if M.shape[-1] == 1:
        return 1.0 / M
    elif M.shape[-1] == 2:
        det = M[..., 0, 0] * M[..., 1, 1] - M[..., 1, 0] * M[..., 0, 1]
        inv = torch.empty_like(M)
        inv[..., 0, 0] = M[..., 1, 1]
        inv[..., 1, 1] = M[..., 0, 0]
        inv[..., 0, 1] = -M[..., 0, 1]
        inv[..., 1, 0] = -M[..., 1, 0]
        return inv / det.unsqueeze(-1).unsqueeze(-1)
    elif M.shape[-1] == 3:
        return inv3d(M, sym=sym)
    else:
        return torch.inverse(M)


def determinant_3d(H):
    """
    Returns the determinants of a batched 3-D matrix
    """
    detH = (
        H[..., 0, 0] * (H[..., 1, 1] * H[..., 2, 2] - H[..., 2, 1] * H[..., 1, 2])
        + H[..., 0, 1] * (H[..., 1, 2] * H[..., 2, 0] - H[..., 1, 0] * H[..., 2, 2])
        + H[..., 0, 2] * (H[..., 1, 0] * H[..., 2, 1] - H[..., 2, 0] * H[..., 1, 1])
    )
    return detH


def eig_3d(H):
    """
    Returns the eigenvalues of a symmetric batched 3-D matrix
    """
    p1 = H[..., 0, 1].pow(2) + H[..., 0, 2].pow(2) + H[..., 1, 2].pow(2)
    q = (H[..., 0, 0] + H[..., 1, 1] + H[..., 2, 2]) / 3
    p2 = (
        (H[..., 0, 0] - q).pow(2)
        + (H[..., 1, 1] - q).pow(2)
        + (H[..., 2, 2] - q).pow(2)
        + 2 * p1
    )
    is_isotropic = p2 <= 6 * torch.finfo(H.dtype).tiny
    safe_p2 = torch.where(is_isotropic, torch.ones_like(p2), p2)
    p = torch.where(is_isotropic, torch.zeros_like(p2), torch.sqrt(safe_p2 / 6))
    safe_p = torch.where(is_isotropic, torch.ones_like(p), p)
    inv_p = torch.where(is_isotropic, torch.zeros_like(p), 1 / safe_p)
    eye = torch.eye(3, dtype=H.dtype, device=H.device)
    B = inv_p.unsqueeze(-1).unsqueeze(-1) * (H - q.unsqueeze(-1).unsqueeze(-1) * eye)
    r = determinant_3d(B) / 2
    r_clamped = r.clamp(-1 + 1e-6, 1 - 1e-6)
    phi = torch.where(
        r <= -1 + 1e-6,
        torch.full_like(r, math.pi / 3),
        torch.where(r >= 1 - 1e-6, torch.zeros_like(r), r_clamped.acos() / 3),
    )

    eig1 = q + 2 * p * torch.cos(phi)
    eig2 = q + 2 * p * torch.cos(phi + (2 * math.pi / 3))
    eig3 = 3 * q - eig1 - eig2
    # eig2 <= eig3 <= eig1
    return eig2, eig3, eig1


def inv3d(H, sym=False):
    """
    Calculates the inverse of a batched 3-D matrix
    """
    detH = determinant_3d(H)
    Hinv = torch.empty_like(H)
    Hinv[..., 0, 0] = H[..., 1, 1] * H[..., 2, 2] - H[..., 1, 2] * H[..., 2, 1]
    Hinv[..., 1, 1] = H[..., 0, 0] * H[..., 2, 2] - H[..., 0, 2] * H[..., 2, 0]
    Hinv[..., 2, 2] = H[..., 0, 0] * H[..., 1, 1] - H[..., 0, 1] * H[..., 1, 0]

    Hinv[..., 0, 1] = H[..., 0, 2] * H[..., 2, 1] - H[..., 0, 1] * H[..., 2, 2]
    Hinv[..., 0, 2] = H[..., 0, 1] * H[..., 1, 2] - H[..., 0, 2] * H[..., 1, 1]
    Hinv[..., 1, 2] = H[..., 0, 2] * H[..., 1, 0] - H[..., 0, 0] * H[..., 1, 2]

    if sym:
        Hinv[..., 1, 0] = Hinv[..., 0, 1]
        Hinv[..., 2, 0] = Hinv[..., 0, 2]
        Hinv[..., 2, 1] = Hinv[..., 1, 2]
    else:
        Hinv[..., 1, 0] = H[..., 2, 0] * H[..., 1, 2] - H[..., 1, 0] * H[..., 2, 2]
        Hinv[..., 2, 0] = H[..., 1, 0] * H[..., 2, 1] - H[..., 2, 0] * H[..., 1, 1]
        Hinv[..., 2, 1] = H[..., 2, 0] * H[..., 0, 1] - H[..., 0, 0] * H[..., 2, 1]
    Hinv = Hinv / detH.unsqueeze(-1).unsqueeze(-1)
    return Hinv
