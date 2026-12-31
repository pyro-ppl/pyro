# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from pyro.distributions import LogNormalNegativeBinomial
from tests.common import assert_close


@pytest.mark.parametrize("num_quad_points", [2, 4])
@pytest.mark.parametrize("shape", [(2,), (4, 3)])
def test_lnnb_shapes(num_quad_points, shape):
    logits = torch.randn(shape)
    total_count = 5.0
    multiplicative_noise_scale = torch.rand(shape)

    d = LogNormalNegativeBinomial(
        total_count, logits, multiplicative_noise_scale, num_quad_points=num_quad_points
    )

    assert d.batch_shape == shape
    assert d.log_prob(torch.ones(shape)).shape == shape

    assert d.expand(shape + shape).batch_shape == shape + shape
    assert d.expand(shape + shape).log_prob(torch.ones(shape)).shape == shape + shape


@pytest.mark.parametrize("total_count", [0.5, 4.0])
@pytest.mark.parametrize("multiplicative_noise_scale", [0.01, 0.25])
def test_lnnb_mean_variance(
    total_count, multiplicative_noise_scale, num_quad_points=128, N=512
):
    logits = torch.tensor(2.0)
    d = LogNormalNegativeBinomial(
        total_count, logits, multiplicative_noise_scale, num_quad_points=num_quad_points
    )

    values = torch.arange(N)
    probs = d.log_prob(values).exp()
    assert_close(1.0, probs.sum().item(), atol=1.0e-6)

    expected_mean = (probs * values).sum()
    assert_close(expected_mean, d.mean, atol=1.0e-6, rtol=1.0e-5)

    expected_var = (probs * (values - d.mean).pow(2.0)).sum()
    assert_close(expected_var, d.variance, atol=1.0e-6, rtol=1.0e-5)


def test_lnnb_zero_count():
    d = LogNormalNegativeBinomial(0.0, torch.tensor([0.0, 2.0]), 0.25)
    assert_close(d.variance, torch.zeros_like(d.mean))


@pytest.mark.parametrize(
    "total_count, logits, noise, expected",
    [
        (1e8, 0.0, 1e-4, 3e8),  # Small noise still contributes at large counts.
        (1.0, -100.0, 10.0, 2.0),  # exp(noise**2) overflows in float32.
    ],
)
def test_lnnb_variance_float32(total_count, logits, noise, expected):
    d = LogNormalNegativeBinomial(
        total_count, torch.tensor(logits, dtype=torch.float32), noise
    )
    assert_close(d.variance, d.mean.new_tensor(expected), rtol=1e-5)
