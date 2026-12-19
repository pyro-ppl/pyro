# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

from copy import copy
from unittest import TestCase

import numpy as np
import torch
import torch.optim
from torch import nn as nn
from torch.distributions import constraints

import pyro
from tests.common import assert_equal


class ParamStoreDictTests(TestCase):
    def setUp(self):
        pyro.clear_param_store()
        self.linear_module = nn.Linear(3, 2)
        self.linear_module2 = nn.Linear(3, 2)
        self.linear_module3 = nn.Linear(3, 2)

    def test_save_and_load(self):
        lin = pyro.module("mymodule", self.linear_module)
        pyro.module("mymodule2", self.linear_module2)
        x = torch.randn(1, 3)
        myparam = pyro.param("myparam", 1.234 * torch.ones(1))

        cost = torch.sum(torch.pow(lin(x), 2.0)) * torch.pow(myparam, 4.0)
        cost.backward()
        params = list(self.linear_module.parameters()) + [myparam]
        optim = torch.optim.Adam(params, lr=0.01)
        myparam_copy_stale = copy(pyro.param("myparam").detach().cpu().numpy())

        optim.step()

        myparam_copy = copy(pyro.param("myparam").detach().cpu().numpy())
        param_store_params = copy(pyro.get_param_store()._params)
        param_store_param_to_name = copy(pyro.get_param_store()._param_to_name)
        assert len(list(param_store_params.keys())) == 5
        assert len(list(param_store_param_to_name.values())) == 5

        pyro.get_param_store().save("paramstore.unittest.out")
        pyro.clear_param_store()
        assert len(list(pyro.get_param_store()._params)) == 0
        assert len(list(pyro.get_param_store()._param_to_name)) == 0
        pyro.get_param_store().load("paramstore.unittest.out")

        def modules_are_equal():
            weights_equal = (
                np.sum(
                    np.fabs(
                        self.linear_module3.weight.detach().cpu().numpy()
                        - self.linear_module.weight.detach().cpu().numpy()
                    )
                )
                == 0.0
            )
            bias_equal = (
                np.sum(
                    np.fabs(
                        self.linear_module3.bias.detach().cpu().numpy()
                        - self.linear_module.bias.detach().cpu().numpy()
                    )
                )
                == 0.0
            )
            return weights_equal and bias_equal

        assert not modules_are_equal()
        pyro.module("mymodule", self.linear_module3, update_module_params=False)
        assert id(self.linear_module3.weight) != id(pyro.param("mymodule$$$weight"))
        assert not modules_are_equal()
        pyro.module("mymodule", self.linear_module3, update_module_params=True)
        assert id(self.linear_module3.weight) == id(pyro.param("mymodule$$$weight"))
        assert modules_are_equal()

        myparam = pyro.param("myparam")
        store = pyro.get_param_store()
        assert myparam_copy_stale != myparam.detach().cpu().numpy()
        assert myparam_copy == myparam.detach().cpu().numpy()
        assert sorted(param_store_params.keys()) == sorted(store._params.keys())
        assert sorted(param_store_param_to_name.values()) == sorted(
            store._param_to_name.values()
        )
        assert sorted(store._params.keys()) == sorted(store._param_to_name.values())


def test_dict_interface():
    param_store = pyro.get_param_store()

    # start empty
    param_store.clear()
    assert not param_store
    assert len(param_store) == 0
    assert "x" not in param_store
    assert "y" not in param_store
    assert list(param_store.items()) == []
    assert list(param_store.keys()) == []
    assert list(param_store.values()) == []

    # add x
    param_store["x"] = torch.zeros(1, 2, 3)
    assert param_store
    assert len(param_store) == 1
    assert "x" in param_store
    assert "y" not in param_store
    assert list(param_store.keys()) == ["x"]
    assert [key for key, value in param_store.items()] == ["x"]
    assert len(list(param_store.values())) == 1
    assert param_store["x"].shape == (1, 2, 3)
    assert_equal(param_store.setdefault("x", torch.ones(1, 2, 3)), torch.zeros(1, 2, 3))
    assert param_store["x"].unconstrained() is param_store["x"]

    # add y
    param_store.setdefault("y", torch.ones(4, 5), constraint=constraints.positive)
    assert param_store
    assert len(param_store) == 2
    assert "x" in param_store
    assert "y" in param_store
    assert sorted(param_store.keys()) == ["x", "y"]
    assert sorted(key for key, value in param_store.items()) == ["x", "y"]
    assert len(list(param_store.values())) == 2
    assert param_store["x"].shape == (1, 2, 3)
    assert param_store["y"].shape == (4, 5)
    assert_equal(param_store.setdefault("y", torch.zeros(4, 5)), torch.ones(4, 5))
    assert_equal(param_store["y"].unconstrained(), torch.zeros(4, 5))

    # remove x
    del param_store["x"]
    assert param_store
    assert len(param_store) == 1
    assert "x" not in param_store
    assert "y" in param_store
    assert list(param_store.keys()) == ["y"]
    assert list(key for key, value in param_store.items()) == ["y"]
    assert len(list(param_store.values())) == 1
    assert param_store["y"].shape == (4, 5)
    assert_equal(param_store.setdefault("y", torch.zeros(4, 5)), torch.ones(4, 5))
    assert_equal(param_store["y"].unconstrained(), torch.zeros(4, 5))

    # remove y
    del param_store["y"]
    assert not param_store
    assert len(param_store) == 0
    assert "x" not in param_store
    assert "y" not in param_store
    assert list(param_store.keys()) == []
    assert list(key for key, value in param_store.items()) == []
    assert len(list(param_store.values())) == 0


def test_scope():
    x0 = torch.randn(())
    z0 = torch.randn(5).exp()
    x1 = torch.randn(3)
    y1 = torch.randn(2, 1).exp()
    y2 = torch.randn(2, 1).exp()
    z2 = torch.randn(1, 4).exp()
    z2 /= z2.sum()

    constraint_table = {
        "z0": constraints.positive,
        "y1": constraints.positive,
        "y2": constraints.positive,
        "z2": constraints.simplex,
    }

    def check_constraint(name):
        expected = constraint_table.get(name, constraints.real)
        actual = param_store._constraints[name[:1]]
        assert actual == expected

    param_store = pyro.get_param_store()

    # Create base scope.
    assert not param_store
    pyro.param("x", x0)
    pyro.param("z", z0, constraint=constraints.positive)
    assert set(param_store) == {"x", "z"}
    assert_equal(pyro.param("x"), x0)
    assert_equal(pyro.param("z"), z0)
    check_constraint("x0")
    check_constraint("z0")

    # Create scope1.
    with param_store.scope() as scope1:
        assert not param_store
        pyro.param("x", x1)
        pyro.param("y", y1, constraint=constraints.positive)
        assert set(param_store) == {"x", "y"}
        assert_equal(pyro.param("x"), x1)
        assert_equal(pyro.param("y"), y1)
        check_constraint("x1")
        check_constraint("y1")
    assert set(param_store) == {"x", "z"}
    assert_equal(pyro.param("x"), x0)
    assert_equal(pyro.param("z"), z0)
    check_constraint("x0")
    check_constraint("z0")

    # Create scope2.
    with param_store.scope() as scope2:
        assert not param_store
        pyro.param("y", y2, constraint=constraints.positive)
        pyro.param("z", z2, constraint=constraints.simplex)
        assert set(param_store) == {"y", "z"}
        assert_equal(pyro.param("y"), y2)
        assert_equal(pyro.param("z"), z2)
        check_constraint("y2")
        check_constraint("z2")
    assert set(param_store) == {"x", "z"}
    assert_equal(pyro.param("x"), x0)
    assert_equal(pyro.param("z"), z0)
    check_constraint("x0")
    check_constraint("z0")

    # Reload scope1.
    with param_store.scope(scope1) as s:
        assert s is scope1
        assert set(param_store) == {"x", "y"}
        assert_equal(pyro.param("x"), x1)
        assert_equal(pyro.param("y"), y1)
        check_constraint("x1")
        check_constraint("y1")
    assert set(param_store) == {"x", "z"}
    assert_equal(pyro.param("x"), x0)
    assert_equal(pyro.param("z"), z0)
    check_constraint("x0")
    check_constraint("z0")

    # Reload scope2.
    with param_store.scope(scope2) as s:
        assert s is scope2
        assert set(param_store) == {"y", "z"}
        assert_equal(pyro.param("y"), y2)
        assert_equal(pyro.param("z"), z2)
        check_constraint("y2")
        check_constraint("z2")
    assert set(param_store) == {"x", "z"}
    assert_equal(pyro.param("x"), x0)
    assert_equal(pyro.param("z"), z0)
    check_constraint("x0")
    check_constraint("z0")


def test_setitem_drops_overwritten_tensor():
    store = pyro.get_param_store()
    store.clear()
    store["w"] = torch.randn(3)
    old = store._params["w"]
    for _ in range(4):
        store["w"] = torch.randn(3)
    assert len(store._param_to_name) == 1
    assert store.param_name(old) is None
    assert store.param_name(store._params["w"]) == "w"


def _assert_store_consistent(store):
    assert len(store._param_to_name) == len(store._params)
    for name, value in store._params.items():
        assert store._param_to_name[value] == name


def test_param_aliasing_another_param():
    store = pyro.get_param_store()
    store.clear()
    a = pyro.param("a", torch.randn(3))
    b = pyro.param("b", a)
    assert_equal(a, b)
    assert store._params["a"] is not store._params["b"]
    assert store.param_name(store._params["a"]) == "a"
    assert store.param_name(store._params["b"]) == "b"
    _assert_store_consistent(store)

    # overwriting one param must not drop the other's name
    store["b"] = torch.zeros(3)
    assert store.param_name(store._params["a"]) == "a"
    _assert_store_consistent(store)


def test_set_state_aliased_tensors():
    store = pyro.get_param_store()
    store.clear()
    pyro.param("x", torch.randn(2))
    shared = torch.randn(3, requires_grad=True)
    state = {
        "params": {"a": shared, "b": shared},
        "constraints": {"a": constraints.real, "b": constraints.real},
    }
    store.set_state(state)
    assert store._params["a"] is not store._params["b"]
    assert_equal(store._params["a"], store._params["b"])
    _assert_store_consistent(store)

    # restoring a state drops stale reverse entries of overwritten tensors
    old = store._params["x"]
    store.set_state(
        {"params": {"x": torch.randn(2)}, "constraints": {"x": constraints.real}}
    )
    assert store.param_name(old) is None
    _assert_store_consistent(store)
