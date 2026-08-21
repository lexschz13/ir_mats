from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING
from scipy.special import roots_legendre
from .kernels import KernelBoseReg, KernelFermi
from .liouville import LegendreExpansion, LegendreFTExpansion
from .__utils import axis_push, axis_pull, pseudo_inv


if TYPE_CHECKING:
    from .__new_types import RealScalar



class IRBasis:
    def __init__(self, beta: RealScalar, wM: RealScalar, P: int = 16, Q: int = 16, th: float = 1e-15,
                 n_sampling: None | int = None):
        if beta <= 0:
            raise ValueError("Beta must be a positive number.")
        if wM <= 0:
            raise ValueError("Max truncation frequency must be a postitive number.")
        
        self.__beta = beta
        self.__wM = wM
        
        self.__fker = KernelFermi(self.beta*self.wM, P, Q, th)
        self.__bker = KernelBoseReg(self.beta*self.wM, P, Q, th)
        
        self.__n_sampling = max(len(self.__fker),len(self.__bker))+1 if n_sampling is None else n_sampling
        if not isinstance(self.__n_sampling, int):
            raise TypeError("Number of samplings must be an integer.")
        if self.__n_sampling <= 0:
            raise ValueError("Number of samplings must be a non-zero positive.")
    
    
    @property
    def beta(self): return self.__beta
    @property
    def wM(self): return self.__wM
    
    @property
    def ub(self):
        return LegendreExpansion(tuple(i for i in range(self.__bker.u.shape[0])),
                                 self.__bker.u.T * np.sqrt(2/self.beta),
                                 domain = [0,self.beta])
    @property
    def uf(self):
        return LegendreExpansion(tuple(i for i in range(self.__fker.u.shape[0])),
                                 self.__fker.u.T * np.sqrt(2/self.beta),
                                 domain = [0,self.beta])
    @property
    def vb(self):
        return LegendreExpansion(tuple(i for i in range(self.__bker.u.shape[0])),
                                 self.__bker.v.T * np.sqrt(1/self.wM),
                                 domain = [-self.wM,self.wM])
    @property
    def vf(self):
        return LegendreExpansion(tuple(i for i in range(self.__fker.u.shape[0])),
                                 self.__fker.v.T * np.sqrt(1/self.wM),
                                 domain = [-self.wM,self.wM])
    @property
    def sb(self): return self.__bker.s*np.sqrt(0.5*self.beta*self.wM)
    @property
    def sf(self): return self.__fker.s*np.sqrt(0.5*self.beta*self.wM)
    
    @property
    def uhatb(self):
        coefs = 2 * self.__bker.u.T * 1j**np.arange(self.__bker.u.shape[0])[None,:] * np.sqrt(0.5*self.beta)
        return LegendreFTExpansion(tuple(i for i in range(self.__bker.u.shape[0])),
                                   coefs, r=np.pi/2)
    @property
    def uhatf(self):
        coefs = 2 * self.__fker.u.T * 1j**np.arange(self.__fker.u.shape[0])[None,:] * np.sqrt(0.5*self.beta)
        return LegendreFTExpansion(tuple(i for i in range(self.__fker.u.shape[0])),
                                   coefs, r=np.pi/2)
    
    @property
    def stau(self):
        return (1+roots_legendre(self.__n_sampling)[0]) * 0.5*self.beta
    
    def __gen_n_sample(self):
        xk = roots_legendre(self.__n_sampling)[0]
        inv_xk = np.sort(1/xk[-(xk.size//2):])
        f = 1/(inv_xk[1]-inv_xk[0])
        s = 1 - f*inv_xk[0]
        return np.round(f*inv_xk + s).astype(int)
    @property
    def smatb(self):
        npos = 2*self.__gen_n_sample()
        return np.concatenate((-npos[::-1], [0], npos))
    @property
    def smatf(self):
        npos = 2*self.__gen_n_sample() - 1
        return np.concatenate((-npos[::-1], npos))
    
    @property
    def ubsamp(self): return self.ub(self.stau).T
    @property
    def ufsamp(self): return self.uf(self.stau).T
    @property
    def uhatbsamp(self): return self.uhatb(self.smatb).T
    @property
    def uhatfsamp(self): return self.uhatf(self.smatf).T
    
    
    def __transform_gfunc(self, matrix, gfunc, axis=-1):
        gfunc = axis_push(gfunc, axis)
        return axis_pull((matrix @ gfunc[...,None])[...,0], axis)
    
    def bose_fit_tau(self, gtau, axis=-1):
        return self.__transform_gfunc(pseudo_inv(self.ubsamp), gtau, axis)
    def fermi_fit_tau(self, gtau, axis=-1):
        return self.__transform_gfunc(pseudo_inv(self.ufsamp), gtau, axis)
    
    def bose_eval_tau(self, gl, axis=-1):
        return self.__transform_gfunc(self.ubsamp, gl, axis)
    def fermi_eval_tau(self, gl, axis=-1):
        return self.__transform_gfunc(self.ufsamp, gl, axis)
    
    def bose_fit_mats(self, giw, axis=-1):
        return self.__transform_gfunc(pseudo_inv(self.uhatbsamp), giw, axis)
    def fermi_fit_mats(self, giw, axis=-1):
        return self.__transform_gfunc(pseudo_inv(self.uhatfsamp), giw, axis)
    
    def bose_eval_mats(self, gl, axis=-1):
        return self.__transform_gfunc(self.uhatbsamp, gl, axis)
    def fermi_eval_mats(self, gl, axis=-1):
        return self.__transform_gfunc(self.uhatfsamp, gl, axis)