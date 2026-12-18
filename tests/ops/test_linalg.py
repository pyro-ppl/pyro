# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.autograd import grad

from pyro.ops.linalg import eig_3d, rinverse
from tests.common import assert_equal


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_eig_3d_isotropic(dtype):
    scale = torch.tensor(2.0, dtype=dtype, requires_grad=True)
    isotropic = scale * torch.eye(3, dtype=dtype)
    zero = torch.zeros(3, 3, dtype=dtype)
    repeated = torch.diag(torch.tensor([1.0, 1.0, 2.0], dtype=dtype))
    anisotropic = torch.diag(torch.tensor([-1.0, 0.0, 3.0], dtype=dtype))
    matrices = torch.stack([isotropic, zero, repeated, anisotropic])

    eigenvalues = torch.stack(eig_3d(matrices), dim=-1)
    assert eigenvalues.dtype == dtype
    torch.testing.assert_close(eigenvalues, torch.linalg.eigvalsh(matrices))
    for i in range(3):
        torch.testing.assert_close(
            grad(eigenvalues[0, i], scale, retain_graph=True)[0],
            torch.tensor(1.0, dtype=dtype),
        )


@pytest.mark.parametrize(
    "A",
    [
        torch.tensor([[17.0]]),
        torch.tensor([[1.0, 2.0], [2.0, -3.0]]),
        torch.tensor([[1.0, 2, 0], [2, -2, 4], [0, 4, 5]]),
        torch.tensor([[1.0, 2, 0, 7], [2, -2, 4, -1], [0, 4, 5, 8], [7, -1, 8, 1]]),
        torch.tensor(
            [
                [1.0, 2, 0, 7, 0],
                [2, -2, 4, -1, 2],
                [0, 4, 5, 8, -4],
                [7, -1, 8, 1, -3],
                [0, 2, -4, -3, -1],
            ]
        ),
        torch.eye(40),
    ],
)
@pytest.mark.parametrize("use_sym", [True, False])
def test_sym_rinverse(A, use_sym):
    d = A.shape[-1]
    assert_equal(rinverse(A, sym=use_sym), torch.inverse(A), prec=1e-8)
    assert_equal(torch.mm(A, rinverse(A, sym=use_sym)), torch.eye(d), prec=1e-8)
    batched_A = A.unsqueeze(0).unsqueeze(0).expand(5, 4, d, d)
    expected_A = torch.inverse(A).unsqueeze(0).unsqueeze(0).expand(5, 4, d, d)
    assert_equal(rinverse(batched_A, sym=use_sym), expected_A, prec=1e-8)
