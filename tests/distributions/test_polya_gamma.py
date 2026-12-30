# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import pyro
from pyro.distributions import TruncatedPolyaGamma
from tests.common import assert_close


@pytest.mark.parametrize("batch_shape", [(), (3,), (2, 1)])
def test_polya_gamma(batch_shape, num_points=20000):
    d = TruncatedPolyaGamma(prototype=torch.ones(1)).expand(batch_shape)

    # test density approximately normalized
    truncation_point = TruncatedPolyaGamma.truncation_point
    x = torch.linspace(1.0e-6, truncation_point, num_points)
    x = x.reshape((num_points,) + (1,) * len(batch_shape))
    x = x.expand((num_points,) + batch_shape)
    prob = (truncation_point / num_points) * torch.logsumexp(d.log_prob(x), dim=0).exp()
    assert_close(prob, torch.tensor(1.0).expand(batch_shape), rtol=1.0e-4)

    # test mean of approximate sampler
    z = d.sample(sample_shape=(3000,))
    mean = z.mean(0)
    assert_close(mean, torch.tensor(0.25).expand(batch_shape), rtol=0.07)


@pytest.mark.parametrize("sample_shape", [(), (5,), (5, 4)])
@pytest.mark.parametrize("batch_shape", [(), (3,), (3, 2)])
def test_sample_shape(batch_shape, sample_shape):
    d = TruncatedPolyaGamma(prototype=torch.ones(1)).expand(batch_shape)
    x = d.sample(sample_shape)
    assert x.shape == sample_shape + batch_shape
    assert x.unique().numel() == x.numel()
    assert d.log_prob(x).shape == sample_shape + batch_shape


def test_plate():
    d = TruncatedPolyaGamma(prototype=torch.ones(1))

    def model():
        with pyro.plate("outer", 4, dim=-2), pyro.plate("inner", 3, dim=-1):
            pyro.sample("x", d)
            pyro.sample("y", d.expand([2]).to_event(1))

    trace = pyro.poutine.trace(model).get_trace()
    trace.compute_log_prob()
    assert trace.nodes["x"]["value"].shape == (4, 3)
    assert trace.nodes["x"]["log_prob"].shape == (4, 3)
    assert trace.nodes["y"]["value"].shape == (4, 3, 2)
    assert trace.nodes["y"]["log_prob"].shape == (4, 3)


def test_plate_observed():
    d = TruncatedPolyaGamma(prototype=torch.ones(1))
    value = torch.tensor(0.25)

    def model():
        with pyro.plate("data", 4):
            pyro.sample("x", d, obs=value)

    trace = pyro.poutine.trace(model).get_trace()
    assert_close(trace.log_prob_sum(), 4 * d.log_prob(value))
