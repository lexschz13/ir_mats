import numpy as np
import ir_mats as irm


Q = 16
lexp = irm.liouville.LegendreExpansion(tuple(i for i in range(Q)), np.eye(Q)) # np.random.random((Q,Q)))
lftexp = irm.liouville.LegendreFTExpansion(tuple(i for i in range(Q)), np.eye(Q)) # np.random.random((Q,Q)))

