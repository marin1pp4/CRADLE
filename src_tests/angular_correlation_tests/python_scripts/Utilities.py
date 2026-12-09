#################################################
# Utilities.py file
#################################################
import numpy as np
from scipy.special import spence, factorial2, gamma
from scipy.integrate import simpson
from sympy.physics.quantum.cg import CG
from sympy.physics.wigner import wigner_9j
from sympy import S
import matplotlib.pyplot as plt
from scipy import integrate
from functools import lru_cache
import re
#from line_profiler import profile

import AO, Constants

#################################################
def get_rank_max(obtd_file: str) -> int:
    """
    Extrait le rank max à partir d'un chemin de fichier OBTD.
    
    Exemple :
    ../OBTDs/11C_ckpot/OBTD_R0123_11C.txt  -> 3
    ../OBTDs/17F_usbd/OBTD_R01234_17F.txt -> 4
    """
    # Cherche le motif R suivi de chiffres
    match = re.search(r'R(\d+)', obtd_file)
    if not match:
        raise ValueError(f"Aucun motif Rxxxx trouvé dans : {obtd_file}")
    
    digits = match.group(1)  # ex: "0123"
    return max(int(d) for d in digits)
    
#################################################
# Read OBTDs file (1st line)
#################################################
@lru_cache(maxsize=None)
def find_nucleus(path):
    """
    Return 
    betatype : beta- or beta+ (=EC also)
    A : number of nucleons
    Z : number of proton
    Ji : total angular momentum of initial state
    nucleus_name : name of initial nucleus (ex : H, He, ...)
    
    :param path: path to obtd file in general
    
    """
    with open(path, newline='\n') as fichier_txt: 
        lines = fichier_txt.readlines()
        beta_type = str(lines[0].split()[1])
        A = int(lines[0].split()[2])
        Z = int(lines[0].split()[3])
        Ji = float(lines[0].split()[4])
        dJ = str(lines[0].split()[5])
        nucleus_name = str(lines[0].split()[6])
    return beta_type, A, Z, Ji, dJ, nucleus_name
#################################################

#################################################
@lru_cache(maxsize=None)
def read_obtd_lines(path, K):
    """
    Read and filter the OBTD file lines for a given K once, then cache the
    result. Previously this exact file read + filter was repeated on every
    single call to every FVNKLs/FANKLs sub-function (FVNKK0, FVNKK1, ...),
    i.e. potentially thousands of times for the same (path, K).

    :param path: path to obtd file
    :param K: multipole order (rank)
    """
    with open(path, newline='\n') as fichier_txt:
        useful_lines = tuple(
            tuple(line.split())
            for line in fichier_txt
            if len(line.split()) == 6 and line.split()[0] == str(K)
        )
    return useful_lines
#################################################

#################################################
def id_subshell_ec(shell):
    """
    Return the electron angular momentum (kappa_e) and the index of the captured shell
    
    :param shell: K, L1, ...
    
    """

    if shell == "K" :
        return -1, 0
    elif shell == "L1" :
        return -1, 1
    elif shell == "L2":
        return 1, 2
    elif shell == "M1":
        return -1, 4
    elif shell == "M2":
        return 1, 5
    else :
        print('error id_subshell_ec')
#################################################
# Calculate the Radius
#################################################
def calc_R(A) :
    """
    Calculate the nuclear radius in function of A in a sophisticated way
    
    :param A: Mass number
    
    """
    return (1.121 * A ** (1. / 3.) + 2.426 * A ** (-1. / 3.) - 6.614 / A)
#################################################

#################################################
# End point energy
#################################################
def Qvalue(mi, mf):
    """
    Provides the Q-value of the transition in units of me c^2
    
    :param mi: Atomic mass of the initial nucleus (in keV)
    :param mf: Atomic mass of the final nucleus (in keV)
    
    """
    delta = mi - mf
    Ecp_max = ( (((delta-Constants.me)/Constants.me)**2) + 2 * ((delta-Constants.me)/Constants.me))/(2*(mf/Constants.me)) # Maximum of kinetic energy of the recoil nucleus
    return (delta)/Constants.me - Ecp_max
    
def end_point(mi, mf, betatype) :
    """
    Calculate the electron end point energy of the transition in units of me c^2
    
    :param mi: Atomic mass of the initial nucleus (in keV)
    :param mf: Atomic mass of the final nucleus (in keV)
    
    """
    delta = mi - mf
    if betatype == "beta-" :
        e0 = (delta + Constants.me)/Constants.me
    elif betatype == "beta+" :
        e0 = (delta - 1*Constants.me)/Constants.me
    Ecp_max = ( (((delta-Constants.me)/Constants.me)**2) + 2 * ((delta-Constants.me)/Constants.me))/(2*(mf/Constants.me)) # Maximum of kinetic energy of the recoil nucleus
    return e0 - Ecp_max
#################################################

#################################################
# Fermi Function
#################################################
def fermi_function(E, Z_daughter, R, betatype):
    """
    Traditional Fermi Function
    
    :param E: Electron energy in units of me c^2
    :param Z: Proton number of the final nuclear state
    :param R: Nuclear radius in units of the electron Compton wavelength
    :param betatype: beta- or beta+ transition
    
    """
    f = 1

    if Z_daughter == 0:
        return f
    
    if betatype == 'beta+' :
        Z_daughter = - abs(Z_daughter)
    
    alphaZ = Constants.ALPHA*Z_daughter 
    g = np.sqrt(1 - alphaZ**2)
    p = np.sqrt(E**2 - 1)
    y = Constants.ALPHA*Z_daughter*E/p

    #We use the traditional Fermi function, i.e. a prefactor 4 instead of 2(1+gamma)

    f = (4
            *np.power(2*p*R, 2*(g-1))
            *np.exp(np.pi*y)
            *(abs(gamma(g+1.j*y))/abs(gamma(1+2*g)))**2)

    return f

def GenFermiFunction(k, E, Z_daughter, R, betatype):
    """
    Generalized Fermi Function in function of k 
    
    :param k: absolute value of kappa
    :param E: Electron energy in units of me c^2
    :param Z: Proton number of the final nuclear state
    :param R: Nuclear radius in units of the electron Compton wavelength
    :param betatype: beta- or beta+ transition
    
    """
    fermi = 1

    if Z_daughter == 0:
        return fermi
        
    if betatype == 'beta+' :
        Z_daughter = - abs(Z_daughter)
        
    p = np.sqrt(np.power(E, 2) - 1)
    g = np.sqrt(np.power(k, 2) - np.power(Constants.ALPHA*Z_daughter, 2))
    y = Constants.ALPHA*Z_daughter*E/p

    fermi = np.power(k*factorial2(2*k-1), 2)*np.power(4, k)*np.power(2*p*R, 2*(g-k))*np.exp(np.pi*y)*np.power(np.abs(gamma(g+1j*y))/gamma(1+2*g), 2)
    return fermi

#################################################

#################################################
# Potential U(r) and V(r)
#################################################
def Ur(r, R):
    """
    Uniform charge distribution
    
    :param R: Nuclear radius
    
    """
    U = np.where(
        r <= R, 
        3 / 2 - 1 / 2 * (r / R) ** 2,  # Condition r <= R
        R / r                          # Condition r > R
        )
    return U

def V(r, Z_daughter, R):
    """
    Potential due to uniform charge distribution
    
    :param Z_daughter: Atomic number of the daughter nucleus
    :param R: Nuclear radius
    
    """
    v = 1.44*Z_daughter/R * Ur(r, R)
    return v
#################################################

def normalized_sf(E, Z_daughter, R, mi, mf, betatype, SF):
    """
    Normalizes the shape factor SF
    
    :param E: Electron energy in units of me c^2
    :param Z_daughter: Proton number of the final nuclear state 
    :param R: Nuclear radius
    :param mi: Atomic mass of the initial nucleus
    :param mf: Atomic mass of the final nucleus
    :param betatype: beta- or beta+ transition
    :param SF: shape factor to normalize
      
    """
    p = np.sqrt(E**2 - 1)
   
    shape_beta = p * E * (end_point(mi, mf, betatype)-E)**2 * fermi_function(E, Z_daughter, R, betatype)
    shape_f = SF * shape_beta
  
    integrate_beta_spectrum = simpson(shape_beta, x=E) 
    integrate_shape_spectrum = simpson(shape_f, x=E)

    norm = integrate_shape_spectrum/integrate_beta_spectrum

    norm_sf = shape_f/shape_beta/norm 
    return norm_sf, norm

#################################################

#################################################
# Coulomb Function
#################################################
def gamma_ke(ke, Z_daughter):
    """
    Coulomb function gamma_ke as per Behrens et al.
    
    :param ke: absolute value of kappa
    :param Z_daughter: Proton number of daughter
    
    """

    gke = np.sqrt(np.power(ke, 2) - np.power(Constants.ALPHA * Z_daughter, 2))
    return gke

def lambda_ke(ke, E, Z_daughter, R, betatype):
    """
    Coulomb function lambda_ke as per Behrens et al.
    
    :param ke: absolute value of kappa
    :param E: Total electron energy in units of me c^2
    :param Z_daughter: Proton number of daughter nucleus
    :param R: Nuclear radius
    :param betatype: beta- or beta+ transition
    
    """

    #lke = (pow(alpha_k(-ke, E, Z, R), 2) + pow(alpha_k(ke, E, Z, R), 2))/(pow(alpha_k(-1, E, Z, R), 2) + pow(alpha_k(1, E, Z, R), 2))
    gk = gamma_ke(ke, Z_daughter)
    g1 = gamma_ke(1, Z_daughter)
    lke = GenFermiFunction(ke, E, abs(Z_daughter), R, betatype)/GenFermiFunction(1, E, abs(Z_daughter), R, betatype)*(ke+gk)/(ke*(1+g1))
    return lke

def mu_ke(ke, E, Z_daughter, R, betatype):
    """
    Coulomb function mu_ke as per Behrens et al.

    :param ke: absolute value of kappa
    :param E: Total electron energy in units of me c^2
    :param Z_daughter: Proton number of daughter nucleus
    :param R: Nuclear radius
    :param betatype: beta- or beta+ transition
    
    """
    gk = gamma_ke(ke, Z_daughter)
    #g1 = gamma_ke(, Z_daughter)

    mke = ke * E/gamma_ke(ke, Z_daughter) * GenFermiFunction(ke, E, abs(Z_daughter), R, betatype)/GenFermiFunction(ke, E, abs(Z_daughter), R, betatype)*(ke-gk)/(ke*(1+gk))
    return 1 + mke  
#################################################
def simpson_uniform_multi(y, dx):

    return dx / 3.0 * (
        y[:, 0]
        + y[:, -1]
        + 4.0 * np.sum(y[:, 1:-1:2], axis=1)
        + 2.0 * np.sum(y[:, 2:-2:2], axis=1)
    )

#################################################
# Center of mass correction for translationally invariance
# cf. Petr Navratil 2004 & 2021
#################################################
def COM_corr(A, com_correction):
    """
    Parameters:
        :param A: Mass number (nb of nucleon)
    
    Return:
        sqrt((A-1)/A)
    """
    if com_correction:
        return np.sqrt((A-1)/A)
    else:
        return 1.0
    
#################################################
# Factor GKLs
# 2 GKLs functions : GKLs and GKLs2
# GKLs function uses Sympy package (takes a long time to compute)
# GKLs2 function read the files in GKLs folder where the values were calculated with GKLs the function (use here to reduce computing time)
#################################################
#@profile
def GKLs(K, L, s, kf, ki):
    """
    GKLs factor
    
    :param N: form factor order
    :param K: |Ji - Jf| < K < Ji + Jf
    :param L: Multipolarity
    :param s: 0 or 1 (spin parallel or anti-parallel)
    :param ki (=kappa_i): initial angular momentum
    :param kf (=kappa_f): final angular momentum 
    :param ji : angular momentum of the subshell of initial state
    :param jf : angular momentum of the subshell of final state
    
    """
    lnf = abs(kf) - 1 if kf < 0 else kf
    lni = abs(ki) - 1 if ki < 0 else ki

    jf = lnf + 0.5 if kf < 0 else lnf - 0.5
    ji = lni + 0.5 if ki < 0 else lni - 0.5

    if s == 0:
        L = K

    CGcoeff = float(CG(S(lnf*2)/2, S(0)/2, S(lni*2)/2, S(0)/2, S(L*2)/2, S(0)/2).doit())
    WC = float(wigner_9j(K, s, L, jf, 1/2, lnf, ji, 1/2, lni).doit())

    GKLs = np.sqrt((2*s+1) * (2*K+1) * (2*lnf+1) * (2*lni+1) * (2*jf+1) * (2*ji+1)) * CGcoeff * WC * np.power(-1, ji-jf) * np.power(1j, lni+lnf+L)
    return float(GKLs) 
"""
#@profile
def GKLs2(K, L, s, kf, ki):
    
    # K   L   ki  kf  GKLs

    t0 = time.perf_counter()
    folder = "../GKLs/"
    GKK0 = "GKK0.txt"
    GKK1 = "GKK1.txt"
    GKKm11 = "GKK-11.txt"
    GKKp11 = "GKK+11.txt"
    gkls = 0
    if (K==L) and (s==0) :
        target_file = folder + GKK0
    elif (K==L) and (s==1) :
        target_file = folder + GKK1
    elif (L==K-1) and (s==1) :
        target_file = folder + GKKm11
    elif (L==K+1) and (s==1) : 
        target_file = folder + GKKp11
    else :
        print('Not included in GKLs file : ', target_file)
        return GKLs(K, L, s, kf, ki)
                
    with open(target_file, newline='\n') as fichier_txt: 
        for lines in fichier_txt :  
            if (K==int(lines.split()[0])) and (L==int(lines.split()[1])) and (ki==int(lines.split()[2])) and (kf==int(lines.split()[3])) :
                gkls = float(lines.split()[4]) 
                break 

    t1 = time.perf_counter()
    print(f"[GKLs2] Temps d’exécution : {t1 - t0:.6f} s")
    return gkls
"""

def GKLs3(K, L, s, kf, ki):
    """
    GKLs factor
    
    :param N: form factor order
    :param K: |Ji - Jf| < K < Ji + Jf
    :param L: Multipolarity
    :param s: 0 or 1 (spin parallel or anti-parallel)
    :param ki (=kappa_i): initial angular momentum
    :param kf (=kappa_f): final angular momentum 
    :param ji : angular momentum of the subshell of initial state
    :param jf : angular momentum of the subshell of final state
    
    """
    folder = "../GKLs/"
    filenames = {
        (0, 0): "GKK0_2.txt",
        (1, 0): "GKK1_2.txt",
        (-1, 1): "GKK-11_2.txt",
        (1, 1): "GKK+11_2.txt"
    }

    if (K == L and s == 0):
        key = (0, 0)
    elif (K == L and s == 1):
        key = (1, 0)
    elif (L == K - 1 and s == 1):
        key = (-1, 1)
    elif (L == K + 1 and s == 1):
        key = (1, 1)
    else:
        return GKLs(K, L, s, kf, ki)

    target_file = folder + filenames[key]

    with open(target_file, newline='\n') as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5:
                continue
            K_, L_, ki_, kf_, val = parts
            if int(K_) == K and int(L_) == L and int(ki_) == ki and int(kf_) == kf:
                return float(val)
    
    return 0.0

#################################################
# In-memory cache of the GKLs files, loaded only once per process
# (instead of re-reading and re-scanning the txt file line by line
# on every single GKLs2 call, which was previously by far the most
# frequently called I/O operation in the whole code).
#################################################
_GKLS_FOLDER = "../GKLs/"
_GKLS_FILENAMES = {
    (0, 0): "GKK0_2.txt",
    (1, 0): "GKK1_2.txt",
    (-1, 1): "GKK-11_2.txt",
    (1, 1): "GKK+11_2.txt",
}
_GKLS_TABLES = {}  # key -> {(K, L, ki, kf): val}
def _load_gkls_table(key):
    table = {}

    target_file = (
        _GKLS_FOLDER
        + _GKLS_FILENAMES[key]
    )

    with open(target_file) as f:
        for line in f:
            parts = line.split()

            if len(parts) != 5:
                continue
                
            K_, L_, ki_, kf_, val = parts

            table[
                (int(K_), int(L_), int(ki_), int(kf_))
            ] = float(val)

    _GKLS_TABLES[key] = table

    return table

@lru_cache(maxsize=None)
def GKLs2(K, L, s, kf, ki):

    if K == L and s == 0:
        key = (0, 0)

    elif K == L and s == 1:
        key = (1, 0)

    elif L == K - 1 and s == 1:
        key = (-1, 1)

    elif L == K + 1 and s == 1:
        key = (1, 1)

    else:
        return GKLs(K, L, s, kf, ki)

    table = _GKLS_TABLES.get(key)

    if table is None:
        table = _load_gkls_table(key)

    return table.get(
        (K, L, ki, kf),
        0
    )

#################################################
def _load_gkls_table(key):
    table = {}
    target_file = _GKLS_FOLDER + _GKLS_FILENAMES[key]
    with open(target_file, newline='\n') as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5:
                continue
            K_, L_, ki_, kf_, val = parts
            table[(int(K_), int(L_), int(ki_), int(kf_))] = float(val)
    _GKLS_TABLES[key] = table
    return table


@lru_cache(maxsize=None)
def GKLs3(K, L, s, kf, ki):
    """
    GKLs factor (cached in memory)

    :param N: form factor order
    :param K: |Ji - Jf| < K < Ji + Jf
    :param L: Multipolarity
    :param s: 0 or 1 (spin parallel or anti-parallel)
    :param ki (=kappa_i): initial angular momentum
    :param kf (=kappa_f): final angular momentum
    :param ji : angular momentum of the subshell of initial state
    :param jf : angular momentum of the subshell of final state

    """
    if (K == L and s == 0):
        key = (0, 0)
    elif (K == L and s == 1):
        key = (1, 0)
    elif (L == K - 1 and s == 1):
        key = (-1, 1)
    elif (L == K + 1 and s == 1):
        key = (1, 1)
    else:
        return GKLs(K, L, s, kf, ki)

    table = _GKLS_TABLES.get(key)
    if table is None:
        table = _load_gkls_table(key)

    return table.get((K, L, ki, kf), 0)
