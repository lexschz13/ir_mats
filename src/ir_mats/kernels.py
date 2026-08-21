from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING
from scipy.integrate import quad_vec
from warnings import warn
from .__scipy_utils import normal_legendre, legendre_factor_spherical_ive


if TYPE_CHECKING:
    from .__new_types import RealScalar
    from numpy.typing import NDArray




def fermi_kernel_mat(L: float, P: int = 16, Q: int = 16) -> NDArray[float]:
    norm_factor = np.sqrt((P+1/2)*(Q+1/2))
    even_integrand = lambda x: (legendre_factor_spherical_ive(np.arange(0,P,2), 0.5*L*x)[:,None]/(1+np.exp(-L*np.abs(x))) *
                                normal_legendre(np.arange(0,Q,2),x)[None,:] * norm_factor)
    odd_integrand = lambda x: (legendre_factor_spherical_ive(np.arange(1,P,2), 0.5*L*x)[:,None]/(1+np.exp(-L*np.abs(x))) *
                                normal_legendre(np.arange(1,Q,2),x)[None,:] * norm_factor)
    
    even_matrix = quad_vec(even_integrand, -1, 1)[0]
    odd_matrix = quad_vec(odd_integrand, -1, 1)[0]
    
    matrix = np.zeros((P,Q))
    matrix[::2,::2] = even_matrix
    matrix[1::2,1::2] = -odd_matrix
    return matrix


def __pseudo_cschc(x: RealScalar | NDArray[RealScalar], L: RealScalar | NDArray[RealScalar()],
                   eps: float = 1e-8) -> RealScalar | NDArray[RealScalar]:
    return (np.abs(L*x+1j*eps)/(1-np.exp(-np.abs(L*x+1j*eps)))).real / abs(L)

def boson_reg_kernel_mat(L: float, P: int = 16, Q: int = 16) -> NDArray[float]:
    norm_factor = np.sqrt((P+1/2)*(Q+1/2))
    even_integrand = lambda x: (__pseudo_cschc(x, L) * legendre_factor_spherical_ive(np.arange(0,P,2), 0.5*L*x)[:,None] *
                                normal_legendre(np.arange(0,Q,2), x)[None,:] * norm_factor)
    odd_integrand = lambda x: (__pseudo_cschc(x, L) * legendre_factor_spherical_ive(np.arange(1,P,2), 0.5*L*x)[:,None] *
                                normal_legendre(np.arange(1,Q,2), x)[None,:] * norm_factor)
    
    even_matrix = quad_vec(even_integrand, -1, 1)[0]
    odd_matrix = quad_vec(odd_integrand, -1, 1)[0]
    
    matrix = np.zeros((P,Q))
    matrix[::2,::2] = even_matrix
    matrix[1::2,1::2] = -odd_matrix
    return matrix



class _Kernel:
    def __init__(self, L: RealScalar, statistics: str, P: int = 16, Q: int = 16, th: float = 1e-15):
        self.__L = L
        if statistics in ["b", "B", "Bose", "boson", "Boson", "bosonic", "Bosonic"]:
            self.__statistics = "B"
            Kmat = boson_reg_kernel_mat(L, P, Q)
        elif statistics in ["f", "F", "Fermi", "fermion", "Fermion", "fermionic", "Fermionic"]:
            self.__statistics ="F"
            Kmat = fermi_kernel_mat(L, P, Q)
        
        u,s,vt = np.linalg.svd(Kmat)
        sz = np.where(s >= th)[0].size
        if sz == s.size:
            warn("Not enough legendre terms to have singular values below your threshold.", UserWarning)
        
        self.__u = u[:,:sz]
        self.__s = s[:sz]
        self.__v = vt.T[:,:sz]
    
    
    @property
    def kernel_matrix(self): return self.u * self.s[None,:] @ self.v.T
    @property
    def u(self): return self.__u
    @property
    def v(self): return self.__v
    @property
    def s(self): return self.__s
    @property
    def L(self): return self.__L
    
    
    def __len__(self):
        return self.s.size


class KernelFermi(_Kernel):
    def __init__(self, L: RealScalar, P: int = 16, Q: int = 16, th: float = 1e-15):
        super().__init__(L, "F", P, Q, th)


class KernelBoseReg(_Kernel):
    def __init__(self, L: RealScalar, P: int = 16, Q: int = 16, th: float = 1e-15):
        super().__init__(L, "B", P, Q, th)