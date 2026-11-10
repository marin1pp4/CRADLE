#################################################
# ME.py file (Matrix Elements = Single-Particle Matrix Element)
# Nuclear Matric Element from Bambynek paper, Orbital electron capture by the nucleus, 1977 
# &
# Table 7 in Nuclear Beta Decay, H.Behrens & W.Bühring, 1971
#################################################
import numpy as np
from scipy.integrate import simpson
#from line_profiler import profile

import Constants, IF, NWF, Utilities

#################################################
# Matrix Elements
"""
:param N: form factor order
:param K: |Ji - Jf| < K < Ji + Jf
:param L: Multipolarity
:param s: 0 or 1 (spin parallel or anti-parallel)
:param k: angular momentum
:param m: total power factor of (meR), (WR), (alphaZ)
:param n: total power factor of (WR), (alphaZ)
:param rho: total power factor of (alphaZ)
:param ki (=kappa_i): initial angular momentum
:param kf (=kappa_f): final angular momentum
:param ni: main radial quantum number of initial state
:param nf: main radial quantum number of final state
:param nui: length scale of the harmonic oscillator function of initial state
:param nuf: length scale of the harmonic oscillator function of final state
:param Ji: total angular momentum of initial state
:param A: Mass number
:param Z : Atomic number
:param R: Nuclar radius
:param gv, ga: Vector, Axial coupling

2 cases : MV.... for Vectoriel or MA.... for Axial
2 cases : M....0 for s = 0 or M....1 for s = 1
"""
#################################################
##@profile
def MVNKK0(N: int, K: int, L: int, s: int, k: int, m: int, n :int, rho: int, ki: int, kf: int, ni: int, nf: int, nui: float, nuf: float, Ji: float, r, A: int, Z: int, R: float, gv: float): # Eq. 2.84a  
  
    lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
    lni = abs(int(ki)) - 1 if ki < 0 else int(ki)
    
    gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
    gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions
    
    pow_r_R = np.power(r, 2) * np.power(r/R, K + 2*N)
    
    # I functions 
    I = IF.I(k, r, m, n, rho, Z, R)

    fct1 = gf * I * gi * pow_r_R 
    fct2 = ff * I * fi * pow_r_R

    #int1 = simpson(fct1, x=r)
    #int2 = simpson(fct2, x=r)
    fcts = np.vstack([fct1, fct2])
    
    dr = r[1] - r[0]
    int1, int2 = Utilities.simpson_uniform_multi(fcts, dr)
    
    # Matrix Element
    MVNKK0 = np.sqrt(2/(2*Ji+1)) * (Utilities.GKLs2(K, K, 0, kf, ki) * int1 + np.sign(kf)*np.sign(ki) * Utilities.GKLs2(K, K, 0, -kf, -ki) * int2)

    return gv * MVNKK0/np.sqrt(2*K+1)

#################################################
##@profile
def MANKK0(N: int, K: int, L: int, s: int, k: int, m: int, n :int, rho: int, ki: int, kf: int, ni: int, nf: int, nui: float, nuf: float, Ji: float, r, A: int, Z: int, R: float, ga: float): # Eq. 2.84c  
   
    lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
    lni = abs(int(ki)) - 1 if ki < 0 else int(ki)
 
    gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
    gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions
    
    pow_r_R = np.power(r, 2) * np.power(r/R, K+2*N)
    
    # I functions 
    I = IF.I(k, r, m, n, rho, Z, R)

    fct1 = gf * I * fi * pow_r_R 
    fct2 = ff * I * gi * pow_r_R

    #int1 = simpson(fct1, x=r)
    #int2 = simpson(fct2, x=r)
    
    fcts = np.vstack([fct1, fct2])
    
    dr = r[1] - r[0]
    int1, int2 = Utilities.simpson_uniform_multi(fcts, dr)
    
    # Matrix Element
    MANKK0 = np.sqrt(2)/np.sqrt(2*Ji+1) * (np.sign(ki)* Utilities.GKLs2(K, K, 0, kf, -ki) * int1 + np.sign(kf) * Utilities.GKLs2(K, K, 0, -kf, ki) * int2)

    return ga * MANKK0/np.sqrt(2*K+1)

#################################################
#@profile
def MVNKL1(N: int, K: int, L: int, s: int, k: int, m: int, n :int, rho: int, ki: int, kf: int, ni: int, nf: int, nui: float, nuf: float, Ji: float, r, A: int, Z: int, R: float, gv: float): # Eq. 2.84d
  
    lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
    lni = abs(int(ki)) - 1 if ki < 0 else int(ki)

    gf, ff = NWF.NWF(nf, kf, nuf, r)
    gi, fi = NWF.NWF(ni, ki, nui, r)
    
    pow_r_R = np.power(r, 2) * np.power(r/R, L+2*N)
    
    # I functions 
    I = IF.I(k, r, m, n, rho, Z, R)

    fct1 = gf * I * fi * pow_r_R 
    fct2 = ff * I * gi * pow_r_R

    #int1 = simpson(fct1, x=r)
    #int2 = simpson(fct2, x=r)
    
    fcts = np.vstack([fct1, fct2])
    
    dr = r[1] - r[0]
    int1, int2 = Utilities.simpson_uniform_multi(fcts, dr)
    
    # Matrix Element
    MVNKL1 = np.sqrt(2.0/(2.0*Ji+1.0)) * (np.sign(ki)*Utilities.GKLs2(K, L, 1, kf, -ki) * int1 + np.sign(kf) * Utilities.GKLs2(K, L, 1, -kf, ki) * int2)
    
    return gv * MVNKL1/np.sqrt(2.0*K+1.0)

#################################################
def MANKL1(N: int, K: int, L: int, s: int, k: int, m: int, n :int, rho: int, ki: int, kf: int, ni: int, nf: int, nui: float, nuf: float, Ji: float, r, A: int, Z: int, R: float, ga: float): # Eq. 2.84b
  
    lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
    lni = abs(int(ki)) - 1 if ki < 0 else int(ki)

    gf, ff = NWF.NWF(nf, kf, nuf, r)
    gi, fi = NWF.NWF(ni, ki, nui, r)
    
    pow_r_R = np.power(r, 2) * np.power(r/R, L+2.0*N)
    
    # I functions 
    I = IF.I(k, r, m, n, rho, Z, R)

    fct1 = gf * I * gi * pow_r_R 
    fct2 = ff * I * fi * pow_r_R

    #int1 = simpson(fct1, x=r)
    #int2 = simpson(fct2, x=r)
    
    fcts = np.vstack([fct1, fct2])
    
    dr = r[1] - r[0]
    int1, int2 = Utilities.simpson_uniform_multi(fcts, dr)
    
    # Matrix Element
    MANKL1 = np.sqrt(2.0/(2.0*Ji+1.0)) * (Utilities.GKLs2(K, L, 1, kf, ki) * int1 + np.sign(kf)*np.sign(ki) * Utilities.GKLs2(K, L, 1, -kf, -ki) * int2)
    return ga * MANKL1/np.sqrt(2.0*K+1.0)

#################################################    
def MVNKLs(N: int, K: int, L: int, s: int, k: int, m: int, n :int, rho: int, ki: int, kf: int, ni: int, nf: int, nui: float, nuf: float, Ji: float, r, A: int, Z: int, R: float, gv: float):
    if s==0 :
        MVNKLs = MVNKK0(N, K, L, 0, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z, R, gv)
    elif s==1 :
        MVNKLs = MVNKL1(N, K, L, 1, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z, R, gv)
    return float(MVNKLs)

def MANKLs(N: int, K: int, L: int, s: int, k: int, m: int, n :int, rho: int, ki: int, kf: int, ni: int, nf: int, nui: float, nuf: float, Ji: float, r, A: int, Z: int, R: float, ga: float):
    if s==0 :
        MANKLs = MANKK0(N, K, L, 0, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z, R, ga)
    elif s==1 :
        MANKLs = MANKL1(N, K, L, 1, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z, R, ga)
    return float(MANKLs)
#################################################
