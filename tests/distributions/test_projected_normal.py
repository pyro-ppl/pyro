# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import pyro.distributions as dist
from tests.common import default_dtype


@pytest.mark.parametrize("strength", [0, 1, 10, 100, 1000])
@pytest.mark.parametrize("dim", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float, torch.double], ids=str)
def test_log_prob(dtype, dim, strength):
    with default_dtype(dtype):
        concentration = torch.full((dim,), float(strength), requires_grad=True)
        value = dist.ProjectedNormal(torch.zeros_like(concentration)).sample([10000])
        d = dist.ProjectedNormal(concentration)

        logp = d.log_prob(value)
        assert logp.max().lt(1 + dim * strength).all()

        logp.sum().backward()
        assert not torch.isnan(concentration.grad).any()


# Log densities at the antipode of the mean direction, computed with mpmath
# at 50 digits of precision.
ANTIPODE_LOG_PROB = {
    2: {
        1.5: -4.44887445401,
        3: -8.78862459281,
        6: -23.4978179254,
        10: -56.4720605693,
        20: -207.836777043,
        100: -5011.04851733,
    },
    3: {
        1.5: -5.61681206265,
        3: -10.3380406852,
        6: -25.5884532068,
        10: -59.02892377,
        20: -211.065699864,
        100: -5015.87977871,
    },
    4: {
        1.5: -6.47232360394,
        3: -11.5353515253,
        6: -27.295007021,
        10: -61.1893160567,
        20: -213.891588226,
        100: -5020.30567486,
    },
}


@pytest.mark.parametrize("strength", [1.5, 3, 6, 10, 20, 100])
@pytest.mark.parametrize("dim", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float, torch.double], ids=str)
def test_log_prob_antipode(dtype, dim, strength):
    concentration = torch.zeros(dim, dtype=dtype)
    concentration[0] = strength
    value = torch.zeros(dim, dtype=dtype)
    value[0] = -1.0
    actual = dist.ProjectedNormal(concentration).log_prob(value).item()
    expected = ANTIPODE_LOG_PROB[dim][strength]
    assert actual == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("strength", [1, 3, 10])
@pytest.mark.parametrize("dim", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_log_prob_half_precision(dtype, dim, strength):
    # strength=1 has no points in the far tail, the others do.
    def log_prob_and_grad(dtype):
        concentration = torch.zeros(dim, dtype=dtype)
        concentration[0] = strength
        concentration.requires_grad_()
        value = torch.zeros(dim, dtype=dtype)
        value[0] = -1.0
        logp = dist.ProjectedNormal(concentration).log_prob(value)
        logp.backward()
        return logp.detach(), concentration.grad

    actual, actual_grad = log_prob_and_grad(dtype)
    expected, expected_grad = log_prob_and_grad(torch.float)
    assert actual.dtype == actual_grad.dtype == dtype
    torch.testing.assert_close(actual.float(), expected, rtol=0.02, atol=0)
    torch.testing.assert_close(actual_grad.float(), expected_grad, rtol=0.02, atol=0)
