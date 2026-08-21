from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING
from scipy.special import eval_legendre, ive


if TYPE_CHECKING:
    from .__new_types import Scalar, RealScalar
    from numpy.typing import NDArray


# def legendre_vec(n: int | NDArray[int], x: Scalar | NDArray[Scalar]) -> Scalar:
#     if not hasattr(n, "__iter__"):
#         return legendre(n)(x).item()
#     lvec_flat = np.array([legendre(ni)(x) for ni in n.flatten()])
#     if hasattr(x, "__iter__"):
#         return lvec_flat.reshape(np.array(n).shape + np.array(x).shape)
#     else:
#         return lvec_flat.reshape(np.array(n).shape)


def normal_legendre(l: int | NDArray[int], x: Scalar | NDArray(Scalar)):
    return eval_legendre(l, x) * np.sqrt(l + 1/2)


def spherical_ive(n: RealScalar | NDArray[RealScalar], x: Scalar | NDArray[Scalar],
                  eps: float = 1e-8) -> Scalar | NDArray[Scalar]:
    if isinstance(np.array(x).flatten()[0], (int, float)):
        return (np.sqrt(np.pi/2/(x+1j*eps)) * ive(n+1/2, x+1j*eps)).real
    else:
        return np.sqrt(np.pi/2/(x+1j*eps)) * ive(n+1/2, x+1j*eps)


def legendre_factor_spherical_ive(n: RealScalar | NDArray[RealScalar], x: Scalar | NDArray[Scalar],
                  eps: float = 1e-8) -> Scalar | NDArray[Scalar]:
    return np.sqrt(n+1/2) * spherical_ive(n, x, eps)