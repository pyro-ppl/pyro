# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

import warnings

import torch

from pyro.distributions.torch import LKJCholesky, TransformedDistribution
from pyro.distributions.transforms.cholesky import CorrMatrixCholeskyTransform

from . import constraints


class LKJCorrCholesky(LKJCholesky):  # DEPRECATED
    def __init__(self, d, eta, validate_args=None):
        warnings.warn(
            "class LKJCorrCholesky(d, eta, validate_args=None) is deprecated "
            "in favor of LKJCholesky(dim, concentration, validate_args=None).",
            FutureWarning,
        )
        super().__init__(d, concentration=eta, validate_args=validate_args)


class LKJ(TransformedDistribution):
    r"""
    LKJ distribution for correlation matrices. The density of a correlation
    matrix :math:`M` is proportional to :math:`\det(M)^{\eta - 1}`, where
    :math:`\eta` is the concentration parameter.

    When ``concentration == 1``, the distribution is uniform over correlation
    matrices. Values greater than 1 favor larger determinants and thus
    correlations closer to zero. Values below 1 favor smaller determinants.

    :param int dim: dimension of the correlation matrices
    :param concentration: positive concentration parameter (default: 1.0)
    :type concentration: float or torch.Tensor

    **References**

    [1] `Generating random correlation matrices based on vines and extended onion method`,
    Daniel Lewandowski, Dorota Kurowicka, Harry Joe
    """

    arg_constraints = {"concentration": constraints.positive}
    support = constraints.corr_matrix

    def __init__(self, dim, concentration=1.0, validate_args=None):
        base_dist = LKJCholesky(dim, concentration)
        self.dim, self.concentration = base_dist.dim, base_dist.concentration
        super(LKJ, self).__init__(
            base_dist, CorrMatrixCholeskyTransform().inv, validate_args=validate_args
        )

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(LKJCholesky, _instance)
        return super(LKJCholesky, self).expand(batch_shape, _instance=new)

    @property
    def mean(self):
        return torch.eye(self.dim).expand(self.batch_shape + (self.dim, self.dim))
