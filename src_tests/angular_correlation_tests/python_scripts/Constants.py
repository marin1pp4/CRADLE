#################################################
# Constants.py file
#################################################
import numpy as np

#################################################
# Physic Constants
#################################################
me = 510.9989461 #keV, electron mass
mp = 938272.046 #keV, proton mass
mn = 939565.4133 #keV, neutron mass
UMASSC2 = 931494.028 # kev, atomic mass ?
NMASSC2 = (mp+mn)/2 # keV, nucleon mass 
mZ = 91187600 # keV, Z boson mass
ALPHA = 1/137.035999710 # fine structure constante
e = np.sqrt( (4.0 * np.pi * ALPHA))
charge_e = 1.6021766208 * 10**(-19) # electron charge in Coulomb unit
amm_p = 2.79284734463 # anomalous magnetic moment of proton
amm_n = -1.91304276 # # anomalous magnetic moment of proton
gM = amm_p-amm_n
r0 = 1.2 # Fermi radius in fm
ERCWL  = 386.15926744 # Electron reduced Compton wave length
hbarc = 197326.9804 # keV
#################################################

#################################################
# Physic Parameters
#################################################
GF = 1.1663788 * 10**(-5) # Fermi Constant
Vud = 0.97435 # Vud element of CKM matrix
Gv = GF*Vud
g5 = 2

# Coupling constants for induced current
fM = (amm_p-1.0-amm_n)/(2.0*NMASSC2/me) # Magnetism
fS = 0 # Scalar 
fT = 0 # Tensor
fP = 0 # Pseudo-scalar
#################################################

#################################################
# Nuclear occupation according with BSG code
#################################################
sm_occupation = [
    1, 0, 1, 2,   1, 1, 1, 6,   1, 1, -1, 8,   1, 2, 1, 14,   2, 0, 1, 16,
    1, 2, -1, 20,  1, 3, 1, 28,   2, 1, 1, 32,  1, 3, -1, 38,   2, 1, -1, 40,
    1, 4, 1, 50,   1, 4, -1, 58,  2, 2, 1, 64,   2, 2, -1, 68,   3, 0, 1, 70,
    1, 5, 1, 82,   1, 5, -1, 92,  2, 3, 1, 100,  2, 3, -1, 106,  3, 1, 1, 110,
    3, 1, -1, 112,  1, 6, 1, 126,  2, 4, 1, 136,  3, 2, 1, 142,  1, 6, -1, 154
]
#################################################

#################################################
# Parameters
#################################################
r_min = 1e-8 # minimal value for the radius (if r=0 somes problems)
r_max = 20 # multiplicator value to fix the maximum value of radius
r_points = 2000 # number of points for the radius

n_coulampl = 9 # number of iteration for coulomb amplitude

nu_method = 3
#################################################
screening = False
screening_method = 1

exchange_method = 2

com_correction = False
#################################################
max_workers = 12
