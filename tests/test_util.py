# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pytest
import torch

from pyro import util

pytestmark = pytest.mark.stage("unit")


def test_warn_if_nan():
    # scalar case
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        x = float("inf")
        msg = "example message"
        y = util.warn_if_nan(x, msg)
        assert y is x
        assert len(w) == 0

        x = float("nan")
        util.warn_if_nan(x, msg)
        # Verify some things
        assert len(w) == 1
        assert msg in str(w[-1].message)

    # tensor case
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        x = torch.ones(2)
        msg = "example message"
        util.warn_if_nan(x, msg)
        x[1] = float("nan")
        util.warn_if_nan(x, msg)
        assert len(w) == 1
        assert msg in str(w[-1].message)

    # grad case
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        x = torch.ones(2, requires_grad=True)
        util.warn_if_nan(x, msg)
        y = x.sum()
        y.backward([torch.tensor(float("nan"))])
        assert len(w) == 1
        assert msg in str(w[-1].message)


def test_warn_if_inf():
    # scalar case
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        x = 3
        msg = "example message"
        y = util.warn_if_inf(x, msg, allow_posinf=True, allow_neginf=True)
        assert y is x
        assert len(w) == 0
        x = float("inf")
        util.warn_if_inf(x, msg, allow_posinf=True)
        assert len(w) == 0
        util.warn_if_inf(x, msg, allow_neginf=True)
        assert len(w) == 1
        assert msg in str(w[-1].message)

    # tensor case
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        x = torch.ones(2)
        util.warn_if_inf(x, msg, allow_posinf=True, allow_neginf=True)
        assert len(w) == 0
        x[0] = float("inf")
        util.warn_if_inf(x, msg, allow_posinf=True)
        assert len(w) == 0
        util.warn_if_inf(x, msg, allow_neginf=True)
        assert len(w) == 1
        assert msg in str(w[-1].message)

    # grad case
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        x = torch.ones(2, requires_grad=True)
        util.warn_if_inf(x, msg, allow_posinf=True)
        y = x.sum()
        y.backward([torch.tensor(float("inf"))])
        assert len(w) == 0

        x.grad = None
        y.backward([torch.tensor(-float("inf"))])
        assert len(w) == 1
        assert msg in str(w[-1].message)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        z = torch.ones(2, requires_grad=True)
        y = z.sum()
        util.warn_if_inf(z, msg, allow_neginf=True)
        y.backward([torch.tensor(-float("inf"))])
        assert len(w) == 0
        z.grad = None
        y.backward([torch.tensor(float("inf"))])
        assert len(w) == 1
        assert msg in str(w[-1].message)


def test_get_script_if_tracing_falls_back_one_at_a_time():
    # torch >= 2.16 has no torch.jit.script, so it must not be looked up eagerly.
    from types import SimpleNamespace

    from pyro.distributions.util import _get_script_if_tracing, _identity_decorator

    def public(fn):
        return fn

    def private(fn):
        return fn

    jit = SimpleNamespace(script_if_tracing=public, _script_if_tracing=private)
    assert _get_script_if_tracing(jit) is public
    assert (
        _get_script_if_tracing(SimpleNamespace(_script_if_tracing=private)) is private
    )
    assert _get_script_if_tracing(SimpleNamespace()) is _identity_decorator


@pytest.mark.parametrize("name", ["trace", "trace_module"])
def test_torch_jit_trace_raises_when_unavailable(monkeypatch, name):
    # PyTorch 2.16 removed torch.jit.trace and torch.jit.trace_module.
    monkeypatch.delattr(torch.jit, name, raising=False)
    fn = {"trace": util.torch_jit_trace, "trace_module": util.torch_jit_trace_module}[
        name
    ]
    with pytest.raises(NotImplementedError, match=f"torch.jit.{name}"):
        fn(lambda x: x, (torch.zeros(1),))
