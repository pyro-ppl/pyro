# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.distributions.transforms import _InverseTransform


class TransformModule(torch.distributions.Transform, torch.nn.Module):
    """
    Transforms with learnable parameters such as normalizing flows should inherit from this class rather
    than `Transform` so they are also a subclass of `nn.Module` and inherit all the useful methods of that class.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __hash__(self):
        return super(torch.nn.Module, self).__hash__()

    @property
    def inv(self):
        """
        The inverse of this transform, a `TransformModule` that shares its parameters.
        """
        inv = self._inv
        if not isinstance(inv, torch.nn.Module):
            inv = _InverseTransformModule(self)
            _cache_inverse(self, inv)
        return inv

    def train(self, mode=True):
        super().train(mode)
        if isinstance(self._inv, torch.nn.Module):
            self._inv.training = mode
        return self


class _InverseTransformModule(_InverseTransform, TransformModule):
    # `_InverseTransform` stores the inverted transform as `_inv`, which registers it
    # as a submodule.

    def __hash__(self):
        return hash(self._inv)


def _cache_inverse(transform, inv):
    inv.training = transform.training
    # Bypass Module.__setattr__: registering the inverse as a submodule would make the
    # module tree cyclic.
    object.__setattr__(transform, "_inv", inv)


class ComposeTransformModule(torch.distributions.ComposeTransform, torch.nn.ModuleList):
    """
    This allows us to use a list of `TransformModule` in the same way as
    :class:`~torch.distributions.transform.ComposeTransform`. This is needed
    so that transform parameters are automatically registered by Pyro's param
    store when used in :class:`~pyro.nn.module.PyroModule` instances.
    """

    def __init__(self, parts, cache_size=0):
        super().__init__(parts, cache_size=cache_size)
        for part in parts:
            if isinstance(part, torch.nn.Module):
                self.append(part)

    def __hash__(self):
        return super(torch.nn.Module, self).__hash__()

    @property
    def inv(self):
        """
        The inverse of this transform, a `ComposeTransformModule` that shares its parameters.
        """
        inv = self._inv
        if not isinstance(inv, torch.nn.Module):
            inv = ComposeTransformModule([part.inv for part in reversed(self.parts)])
            _cache_inverse(self, inv)
            object.__setattr__(inv, "_inv", self)
        return inv

    def train(self, mode=True):
        super().train(mode)
        if isinstance(self._inv, torch.nn.Module):
            self._inv.training = mode
        return self

    def with_cache(self, cache_size=1):
        if cache_size == self._cache_size:
            return self
        return ComposeTransformModule(self.parts, cache_size=cache_size)
