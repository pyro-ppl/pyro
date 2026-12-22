# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

"""
Check that an installed Pyro package can be imported and can train a tiny model.

This is run by .github/workflows/release-draft.yml. See RELEASING.md.
"""

import argparse

import torch

import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoNormal
from pyro.optim import ClippedAdam


def model(data):
    loc = pyro.sample("loc", dist.Normal(0.0, 10.0))
    with pyro.plate("data", len(data)):
        pyro.sample("obs", dist.Normal(loc, 1.0), obs=data)


def main(args):
    assert pyro.__version__ == args.version, pyro.__version__
    pyro.set_rng_seed(0)
    data = torch.randn(100) + 3.0
    guide = AutoNormal(model)
    svi = SVI(model, guide, ClippedAdam({"lr": 0.1}), Trace_ELBO())
    for _ in range(200):
        svi.step(data)
    loc = guide.median(data)["loc"].item()
    assert abs(loc - data.mean().item()) < 0.5, loc
    print(f"Pyro {pyro.__version__} works with torch {torch.__version__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pyro release smoke test")
    parser.add_argument("version", help="expected Pyro version, e.g. 1.2.3")
    main(parser.parse_args())
