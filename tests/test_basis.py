import numpy as np
import ir_mats as irm
import matplotlib.pyplot as plt
from scipy.special import roots_legendre
from scipy.integrate import quad


irb = irm.IRBasis(1000, 8, n_sampling=92)
tauk = (1+roots_legendre(92)[0]) * 0.5*irb.beta
wr = np.linspace(-irb.wM, irb.wM, 201)
# irb.uf[0]
# irb.uhatf[0]

w = -0.1
giw = 1/(1j*np.pi*irb.smatf/irb.beta - w)
gl = irb.fermi_fit_mats(giw).real
gtau = irb.fermi_eval_tau(gl)
# gtau = -np.exp(-w*irb.stau)/(1+np.exp(-w*irb.beta))
# gl = irb.fermi_fit_tau(gtau)
# giw = irb.fermi_eval_mats(gl)

ftau = 0.5*(gtau + gtau[::-1])
fl = irb.fermi_fit_tau(ftau)
fiw = irb.fermi_eval_mats(fl)


wh = np.where(np.abs(irb.smatf) < 100)
plt.plot(irb.smatf[wh]*np.pi/irb.beta, np.abs(fiw[wh]))
plt.show()

plt.plot(irb.stau, ftau)
plt.show()


# plt.plot(tauk, np.sum(irb.uf(tauk).T * fl, axis=-1))
# plt.show()

plt.plot(irb.smatf[wh]*np.pi/irb.beta, np.abs(giw[wh]))
plt.show()


plt.plot(irb.stau, gtau)
plt.show()


# plt.plot(tauk, np.sum(irb.uf(tauk).T * gl, axis=-1))
# plt.show()