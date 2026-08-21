from __future__ import annotations

import numpy as np
# import functools as ft
from typing import TYPE_CHECKING
from scipy.special import eval_legendre, spherical_jn, factorial # legendre, comb
from scipy.integrate import quad_vec


if TYPE_CHECKING:
    from typing import Iterable, Callable
    from numpy.typing import NDArray
    from .__new_types import RealScalar, Scalar, ArrayKey


def normal_legendre(l, x):
    return eval_legendre(l, x) * np.sqrt(l + 1/2)


def fd_coefs(n: int, p: int = 8) -> NDArray[RealScalar]:
    # Finite direrences large stencil coefs
    # n: derivative order
    # p: truncation step order
    M = n + p - 1
    M += (1-M%2)
    k = M//2
    i = np.arange(-k,k+1)
    m = np.arange(M)
    V = i**m[:,None]

    b = np.zeros(M)
    b[n] = factorial(n)

    c, resd, rank, s = np.linalg.lstsq(V, b)
    return c, M



class FuncSet:
    def __init__(self, func_generator: Callable[[int | NDArray[int], Scalar | NDArray[Scalar]], Scalar | NDArray[Scalar]],
                 func_indices: NDArray[int]):
        self.__func_generator = func_generator
        self.__func_indices = np.asarray(func_indices)
    
    
    @property
    def shape(self): return self.__func_indices.shape
    @property
    def ndim(self): return self.__func_indices.ndim
    
    
    def deriv(self, x, order: int = 1, h: float = 0.02, p: int = 8):
        if order == 0:
            return self(x)
        
        c, M = fd_coefs(order, p)
        j = np.arange(-(M//2), M//2+1)
        steps_eval = self(np.asarray(x)[...,None] + j*h)
        delta = np.sum(steps_eval * c, axis=-1)
        
        return delta * h**-order
    
    
    def __call__(self, x):
        x = np.asarray(x)
        fi = self.__func_indices.reshape(self.__func_indices.shape + (1,)*x.ndim)
        xr = x.reshape((1,)*self.__func_indices.ndim + x.shape)
        return self.__func_generator(fi, xr)
    
    def __getitem__(self, key):
        return FuncSet(self.__func_generator, self.__func_indices[key])



class _LiouvilleExpansion:
    def __init__(self, func_set: FuncSet,
                 coefs: NDArray[Scalar], domain: Iterable[RealScalar] = [-np.inf, np.inf], discrete: bool = False):
        
        # if not hasattr(liouv_basis, "__iter__"):
        #     raise TypeError("Liouville expansion basis must be an iterable of callables.")
        
        # if not np.all([hasattr(f, "__call__") for f in liouv_basis]):
        #     raise TypeError("Liouville expansion basis must be an iterable of callables.")

        self.__func_set = func_set
        self.coefs = coefs # Setter defined
        self.__domain = domain
        self.__discrete = discrete
        
    @property
    def func_set(self): return self.__func_set
    @property
    def coefs(self): return self.__coefs
    @coefs.setter
    def coefs(self, coefs):
        self.__coefs = np.asarray(coefs) # Last axes contains expansion
                                         # If only one callable on basis only structure shape
        if self.func_set.shape != self.coefs.shape[-self.func_set.ndim:]:
            raise ValueError("Last axes of coeffitients must contain the expansion information.")
    @property
    def domain(self): return self.__domain
    @property
    def discrete_var(self): return self.__discrete
    
    
    def deriv(self, x, order: int = 1, h: None | float = None):
        if order == 0:
            return self.__call__(x)
        if self.discrete_var:
            raise TypeError("This expanison is discrete, no derivative defined.")
        
        if h is None:
            h = 0.01 * (self.domain[1] - self.domain[0])
        
        return np.tensordot(self.coefs, self.func_set.deriv(x, order, h),
                            [range(-self.func_set.ndim,0), range(self.func_set.ndim)])
    
    
    def overlap(self, f: Callable) -> NDArray[Scalar]:
        return quad_vec(lambda x: f(x)*self(x), self.domain[0], self.domain[1])[0]
    
    
    # def __var_restriction_check(self, x):
    #     if hasattr(x, "__iter__"):
    #         x = np.array(x)
    #         if self.discrete_var and not np.issubdtype(x.dtype, np.integer):
    #             raise TypeError("This expansion is discrete.")
    #         if np.any(x < self.domain[0]) or np.any(x > self.domain[1]):
    #             raise ValueError("Input outside of domain.")
    #     else:
    #         if self.discrete_var and not np.issubdtype(type(x), np.integer):
    #             raise TypeError("this expansion is discrete.")
    #         if x<self.domain[0] or x>self.domain[1]:
    #             raise ValueError("Input outside of domain.")
    
    def __call__(self, x):
        # self.__var_restriction_check(x)
        # if hasattr(x, "__iter__"):
        #     x = np.array(x)
            # return np.sum([self.coefs[(Ellipsis,i) + (None,)*x.ndim] *
            #                self.liouv_basis[i](x)[(None,)*(self.coefs.ndim-1)]
            #                for i in range(len(self.liouv_basis))],
            #               axis=0)
        # else:
        #     return np.sum([self.coefs[...,i]*self.liouv_basis[i](x)
        #                    for i in range(len(self.liouv_basis))],
        #                   axis=0)
        x = np.asanyarray(x)
        if self.discrete_var and not np.issubdtype(x.dtype, np.integer):
            raise TypeError("This expansion is discrete.")
        if np.any(x < self.domain[0]) or np.any(x > self.domain[1]):
            raise ValueError("Input outside of domain.")
        return np.tensordot(self.coefs, self.func_set(x), [range(-self.func_set.ndim,0), range(self.func_set.ndim)])
    
    
    def _getargs(self, key):
        return self.func_set, self.coefs[key], self.domain, self.discrete_var
    
    def __getitem__(self, key: ArrayKey):
        try:
            self.coefs[...,0][key]
        except IndexError as ierr:
            raise IndexError("Key is applied to first n-1 coefs dims, " + str(ierr))
        except KeyError as kerr:
            raise KeyError("Key is applied to first n-1 coefs dims, " + str(kerr))
        key = tuple(key) + (slice(None),) if hasattr(key, "__iter__") else (key,) + (slice(None),)
        return type(self)(*self._getargs(key))


class LegendreExpansion(_LiouvilleExpansion):
    def __init__(self, poly_list: int | Iterable[int], coefs: NDArray[Scalar],
                 domain: Iterable[RealScalar] = [-1,1]):
        
        if not hasattr(poly_list, "__iter__"):
            raise TypeError("Legendre FT expansion require a list of polynomial basis.")
        
        if not np.issubdtype(np.array(poly_list).dtype, np.integer):
            raise TypeError("Legendre expansion only accepts integer indeces for function basis.")
        
        stretch = 2/(domain[1]-domain[0])
        shift =  1 - stretch*domain[1]
        
        # Normalized polynomials
        func_set = FuncSet(lambda l,t: normal_legendre(l, stretch*t+shift), poly_list)
        super().__init__(func_set, coefs, domain)
        
        self.__poly_list = poly_list
    
    def _getargs(self, key):
        return self.__poly_list, self.coefs[key], self.domain



class LegendreFTExpansion(_LiouvilleExpansion):
    def __init__(self, poly_list: int | Iterable[int], coefs: NDArray[Scalar], r: RealScalar = np.pi/2):
        
        if not hasattr(poly_list, "__iter__"):
            raise TypeError("Legendre FT expansion require a list of polynomial basis.")
        
        if not np.issubdtype(np.array(poly_list).dtype, np.integer):
            raise TypeError("Legendre FT expansion only accepts integer indeces for function basis.")
        
        func_set = FuncSet(lambda t,l: (-1)**abs(t) * spherical_jn(l, r*t) * np.sqrt(l+1/2), poly_list)
        super().__init__(func_set, coefs, discrete=True)
        
        self.__poly_list = poly_list
        self.__r = r
        
    def _getargs(self, key):
        return self.__poly_list, self.coefs[key], self.__r
