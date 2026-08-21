from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import NDArray
    # from typing import Any, Iterable
    # from io import TextIOWrapper
    # from sparse_ir import FiniteTempBasis, TauSampling, MatsubaraSampling
    # from ..sym_matrix.sym_matrix import _AbstractMatrix
    # from .__new_types import Scalar, RealScalar



###############################################################################
# Axes accomodation

def axis_push(array: NDArray, axis: int) -> NDArray:
    # Pushes axis to -1, compatible with np funcionalities
    if axis < -array.ndim or axis >= array.ndim:
        raise np.exceptions.AxisError()
    axis %= array.ndim
    if axis==array.ndim-1:
        return array
    return array.transpose([i for i in range(axis)] + [i for i in range(axis+1,array.ndim)] + [axis])


def axis_pull(array: NDArray, axis: int) -> NDArray:
    # Returns to original axis position
    if axis < -array.ndim or axis >= array.ndim:
        raise np.exceptions.AxisError()
    axis %= array.ndim
    if axis==array.ndim-1:
        return array
    return array.transpose([i for i in range(axis)] + [-1] + [i for i in range(axis,array.ndim-1)])


###############################################################################
# Matrices

def pseudo_inv(M: NDArray) -> NDArray:
    return np.linalg.inv(M.T.conj() @ M) @ M.T.conj()