#################################################
# NWF.py file (Nuclear Wave Functions)
#################################################
import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.special import binom, eval_genlaguerre, factorial, factorial2#, sph_harm
from scipy import integrate
from sympy.physics.quantum.cg import CG
from sympy.physics.wigner import wigner_9j
from sympy import S
from functools import lru_cache

import Constants

#################################################
# Nuclear wave function for Harmonic Oscillator case (HO)
#################################################
def get_occupation_numbers(N: int):
    """
    Calculate the occupation numbers of the shell model orbitals assuming the jj- coupling scheme
    
    :param N: Number of nucleon
    
    """
    occ_numbers = [1, 0, 1, min(N, 2)]

    for i in range(4, len(Constants.sm_occupation), 4):
        if N > Constants.sm_occupation[i - 1]:
            occ_numbers.append(Constants.sm_occupation[i])
            occ_numbers.append(Constants.sm_occupation[i + 1])
            occ_numbers.append(Constants.sm_occupation[i + 2])
            occ_numbers.append(min(N - Constants.sm_occupation[i - 1], 
                                    Constants.sm_occupation[i + 3] - Constants.sm_occupation[i - 1]))
    return occ_numbers
  
    
def calc_nu(R: float, Z: int, A: int, method: int):
    """
    Calculate the length scale nu of a HO state using the nuclear RMS (equivalent to R) radius and the number of proton Z
    
    :param R: Nuclear radius
    :param Z: Atomic number
    :param method: Number of the method 
                   1 : Nilsson, S., 1955, Mat. Fys. Medd. Dan. Viedensk. Selsk. 29, 1.
                   2 : (P. Ring, P. Schuck: The Nuclear Many-Body Problem)
                   3 : Blomqvist–Molinari formula (J. Blomqvist, A. Molinari: Nucl. Phys. A 106, 545 (1968))
    
    """
    if method == 1 :
        rms = R * np.sqrt(3/5) # root mean square nuclear radius
        occ_numbers = get_occupation_numbers(Z)

        s = 0.0
        for i in range(0, len(occ_numbers), 4):
            s += (4 * occ_numbers[i] + 2 * occ_numbers[i + 1] - 1) * occ_numbers[i + 3]
        nu = s / Z / 4.0 / rms / rms
    
    elif method == 2 :
        b = 0.836 * R * np.power(A, -1/6)
        nu = 1/(2*b**2)
        
    elif method ==3 : 
        hw = 45 * A**(-1.0/3) - 25 * A**(-2.0/3)
        b = Constants.hbarc*10**(-3)/np.sqrt(Constants.mn*10**(-3)*hw)
        nu = 1/(2*b**2)
    
    if (A == 1) :
        nu = 1e-10 
        
    return nu


def radial_ho(n: int, l: int, nu: float, r):
    """
    Wave function normalized by r^2
    
    :param n: main radial quantum number (n > 0, n = 1, 2, 3, ...)
    :param l: orbital quantum number
    :param nu: length scale of the harmonic oscillator function
    
    """
    k = n - 1
    
    # Normalisation factor
    N = np.sqrt(
        np.sqrt(2 * nu**3 / np.pi) * 2**(k + 2 * l + 3) *
        factorial(k) * nu**l /
        factorial2(2 * k + 2 * l + 1)
    )

    # Generalized Laguerre polynomial
    gl = eval_genlaguerre(k, l + 0.5, 2*nu * r**2)
    wf = N * r**(l) * np.exp(-nu * r**2) * gl
    return wf

_NWF_CACHE = {}
def NWF(n: int, k: int, nu: float, r): # l = k (kappa)
    """
    Return the Large (L) and the Small (S) Nuclear Wave Functions
    
    :param n: main radial quantum number (n > 0, n = 1, 2, 3, ...)
    :param l: orbital quantum number
    :param nu: length scale of the harmonic oscillator function
    
    """
    #cache_key = (n, k, round(float(nu), 12), r.tobytes())
    cache_key = (id(r), n, k, round(float(nu), 12))
    cached = _NWF_CACHE.get(cache_key)
    if cached is not None:
        return cached
        
    l = abs(int(k)) - 1 if k < 0 else int(k)
 
    if l == -1 :
        l = 0
    
    dr = r[1]-r[0]
    LNWF = radial_ho(n, l, nu, r) # [LNWF] = [fm^{-3/2}]
    
    SNWF = Constants.hbarc/(2.0*Constants.UMASSC2) * (np.gradient(LNWF, r) + (k+1)/r * LNWF) # [SNWF] = hbarc * [fm^{-5/2}] = [fm^{-3/2}]
    
    norm = np.sqrt(integrate.simpson((LNWF**2+np.array(SNWF)**2)*r**2, x=r))
    result = (LNWF/norm, SNWF/norm)
    _NWF_CACHE[cache_key] = result
    return result
#################################################
"""
#################################################
# Spherical Harmonique (scalar and vector) not used 
#################################################
def Y(M, L):#, teta, psi):
    
    #Calculate the spherical harmonic
    #M : Magnetic quantum number
    #L : orbital quantum number
    #teta, psi : 2 spherical coodinates
    
    
    teta = np.linspace(0, np.pi, 2000)
    psi = np.linspace(0, 2*np.pi, 2000)
    teta, psi = np.meshgrid(teta, psi)
    xyz = np.array([np.sin(teta)*np.sin(psi), np.sin(teta)*np.cos(psi), np.cos(teta)])
    
    Y = sph_harm(M, L, teta, psi)
    if M < 0 :
        Y = np.sqrt(2) * pow(-1, M) * np.imag(Y)
    elif M > 0:
        Y = np.sqrt(2) * pow(-1, M) * np.real(Y)
    else :
        Y = sph_harm(0, L, teta, psi)

    #Yx, Yy, Yz = xyz * abs(Y)
    return Y    
    
def TMLL0(M, L, teta, psi):
    return pow(1j, L) * Y(M, L, teta, psi)

def TMKL1(M, K, L, teta, psi, j1, m1, j2, j3):
    ep1 = - 1/np.sqrt(2) * np.array([1, 1j, 0])
    em1 = 1/np.sqrt(2) * np.array([1, -1j, 0])
    e0 = np.array([0, 0, 1])
    j2 = 2

    T = (CG(S(j1)/2, S(m1)/2, S(j2)/2, S(-2)/2, S(j3)/2, S(2)/2).doit()*ep1*Y(M, L, teta, psi) + CG(S(j1)/2, S(m1)/2, S(j2)/2, S(0)/2, S(j3)/2, S(0)/2).doit()*e0*Y(M, L, teta, psi) + CG(S(j1)/2, S(m1)/2, S(j2)/2, S(2)/2, S(j3)/2, S(-2)/2).doit()*em1*Y(M, L, teta, psi))
    return T * pow(1j, L) * pow(-1, L-K+1)
#################################################
"""
