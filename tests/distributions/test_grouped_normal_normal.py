# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from pyro.distributions import GroupedNormalNormal, Normal
from tests.common import assert_close


def test_grouped_normal_normal(num_groups=3, num_samples=10**5):
    prior_scale = torch.rand(num_groups)
    prior_loc = torch.randn(num_groups)
    group_idx = torch.cat(
        [torch.arange(num_groups), torch.arange(num_groups), torch.zeros(2).long()]
    )
    values = torch.randn(group_idx.shape)
    obs_scale = torch.rand(group_idx.shape)

    # shape checks
    gnn = GroupedNormalNormal(prior_loc, prior_scale, obs_scale, group_idx)
    assert gnn.log_prob(values).shape == ()
    posterior = gnn.get_posterior(values)
    loc, scale = posterior.loc, posterior.scale
    assert loc.shape == scale.shape == (num_groups,)

    # test correctness of log_prob
    prior_scale = 1 + torch.rand(1).double()
    prior_loc = torch.randn(1).double()
    group_idx = torch.zeros(2).long()
    values = torch.randn(group_idx.shape)
    obs_scale = 0.5 + torch.rand(group_idx.shape).double()

    gnn = GroupedNormalNormal(prior_loc, prior_scale, obs_scale, group_idx)
    actual = gnn.log_prob(values).item()

    prior = Normal(0.0, prior_scale)
    z = prior.sample(sample_shape=(num_samples // 2,))
    z = torch.cat([prior_loc + z, prior_loc - z])
    log_likelihood = Normal(z, obs_scale).log_prob(values).sum(-1)
    expected = torch.logsumexp(log_likelihood, dim=-1).item() - math.log(num_samples)

    assert_close(actual, expected, atol=0.001)


@pytest.mark.parametrize("dtype, noise", [(torch.float32, 1e-4), (torch.float64, 1e-9)])
def test_log_prob_small_observation_noise(dtype, noise):
    prior_loc = torch.tensor([0.0, 1.0, 2.0], dtype=dtype, requires_grad=True)
    prior_scale = torch.tensor([1.0, 2.0, 3.0], dtype=dtype, requires_grad=True)
    obs_scale = torch.tensor(noise, dtype=dtype)
    group_idx = torch.tensor([0, 2, 0])  # The middle group is unobserved.
    values = torch.tensor([2.0, 1.0, 2.0], dtype=dtype, requires_grad=True)
    actual = GroupedNormalNormal(prior_loc, prior_scale, obs_scale, group_idx).log_prob(
        values
    )

    # The normalized sum and difference of the two observations in group 0
    # are independent. Only the sum includes the shared latent variance.
    root_two = math.sqrt(2)
    expected = (
        Normal(
            root_two * prior_loc[0], torch.hypot(root_two * prior_scale[0], obs_scale)
        ).log_prob((values[0] + values[2]) / root_two)
        + Normal(0.0, obs_scale).log_prob((values[0] - values[2]) / root_two)
        + Normal(prior_loc[2], torch.hypot(prior_scale[2], obs_scale)).log_prob(
            values[1]
        )
    )
    torch.testing.assert_close(actual, expected)
    inputs = prior_loc, prior_scale, values
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs)
    )


def test_log_prob_promotes_prior_scale():
    prior_loc = torch.tensor([0.25, -0.5], dtype=torch.float32, requires_grad=True)
    prior_scale = torch.tensor([1.5, 2.0], dtype=torch.float64, requires_grad=True)
    obs_scale = torch.tensor([0.5, 1.0], dtype=torch.float32, requires_grad=True)
    group_idx = torch.tensor([1, 0])
    values = torch.tensor([1.5, 0.75], dtype=torch.float32, requires_grad=True)
    actual = GroupedNormalNormal(prior_loc, prior_scale, obs_scale, group_idx).log_prob(
        values
    )

    # A single observation in each group has the sum of the two variances.
    marginal = Normal(
        prior_loc[group_idx], torch.hypot(prior_scale[group_idx], obs_scale)
    )
    expected = marginal.log_prob(values).sum()
    torch.testing.assert_close(actual, expected)
    inputs = prior_loc, prior_scale, obs_scale, values
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs)
    )
