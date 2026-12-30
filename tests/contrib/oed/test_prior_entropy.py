# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

import pyro
import pyro.distributions as dist
import pyro.optim as optim
from pyro.contrib.oed.eig import posterior_eig
from tests.common import assert_equal


def normal_prior():
    return dist.Normal(0.0, 2.0)


def mixture_prior():
    # This has no closed form entropy.
    return dist.MixtureSameFamily(
        dist.Categorical(torch.tensor([0.5, 0.5])),
        dist.Normal(torch.tensor([-10.0, 10.0]), torch.tensor([2.0, 2.0])),
    )


NORMAL_ENTROPY = 0.5 * math.log(2 * math.pi * math.e * 2.0**2)
# The components do not overlap, so choosing one of them adds log(2).
MIXTURE_ENTROPY = NORMAL_ENTROPY + math.log(2.0)


@pytest.mark.parametrize(
    "prior, prior_entropy_kwargs, prior_entropy",
    [
        (normal_prior, {}, NORMAL_ENTROPY),
        (normal_prior, {"mean_field": True}, NORMAL_ENTROPY),
        (normal_prior, {"mean_field": False}, NORMAL_ENTROPY),
        (
            normal_prior,
            {"mean_field": False, "num_prior_samples": 10000},
            NORMAL_ENTROPY,
        ),
        (mixture_prior, {}, MIXTURE_ENTROPY),
        (mixture_prior, {"mean_field": True}, MIXTURE_ENTROPY),
        (mixture_prior, {"num_prior_samples": 10000}, MIXTURE_ENTROPY),
    ],
)
def test_posterior_eig_prior_entropy(prior, prior_entropy_kwargs, prior_entropy):
    pyro.set_rng_seed(0)
    pyro.clear_param_store()
    kwargs = dict(prior_entropy_kwargs)

    def model(design):
        with pyro.plate_stack("plate", design.shape[:-1]):
            theta = pyro.sample("theta", prior())
            pyro.sample("y", dist.Normal(theta * design[..., 0], 1.0))

    def guide(y_dict, design, observation_labels, target_labels):
        scale = pyro.param("scale", torch.tensor(2.0))
        with pyro.plate_stack("plate", design.shape[:-1]):
            pyro.sample("theta", dist.Normal(y_dict["y"], scale))

    def estimate(eig):
        pyro.set_rng_seed(0)
        return posterior_eig(
            model,
            torch.ones(3, 1),
            "y",
            "theta",
            num_samples=10,
            num_steps=1,
            guide=guide,
            optim=optim.Adam({"lr": 0.0}),
            eig=eig,
            prior_entropy_kwargs=prior_entropy_kwargs,
        )

    # The two estimates share their seed, so they differ by the prior entropy.
    actual = estimate(eig=True) + estimate(eig=False)
    assert_equal(actual, torch.full((3,), prior_entropy), prec=0.1)
    assert prior_entropy_kwargs == kwargs
