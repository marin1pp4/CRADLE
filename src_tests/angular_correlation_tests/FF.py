#################################################
# FF.py file (Form Factor)
# Form factor from Bambynek paper, Orbital electron capture by the nucleus, 1977 (for beta+ and electron capture) 
# &
# Table 6 in Nuclear Beta Decay, H.Behrens & W.Bühring, 1971 (for beta-)
#################################################
import numpy as np
import sys
from scipy.integrate import simpson
import warnings
#from line_profiler import profile
warnings.filterwarnings("ignore", category=DeprecationWarning)

import Constants, IF, ME, NWF, Utilities

#################################################
# Form Factor
"""
:param N: form factor order
:param K: multipole order of the transition : |Ji - Jf| <= K <= Ji + Jf
:param L: Multipolarity
:param s: 0 or 1 (spin parallel or anti-parallel)
:param k: angular momentum
:param m: total power factor of (meR), (WR), (alphaZ)
:param n: total power factor of (WR), (alphaZ)
:param rho: total power factor of (alphaZ)
:param gv, ga: Vector, Axial coupling
:param E0: Electron endpoint energy in units of me c^2
:param cvc: True or False (for FVNKLs and FNKLs functions)
:param betatype: beta- or beta+ transition
:param path: path to OBTD file

2 cases : FV.... for Vectoriel or FA.... for Axial
2 cases : F....0 for s = 0 or F....1 for s = 1
F..KKm11 = F..KK-11
F..KKp11 = F..KK+11
"""
#################################################
#@profile
def FVNKK0(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, gv: float, E0: float, R: float, betatype, path) : # Eq. 2.102a
    _, A, Z_mother, Ji, _, nucleus_name = Utilities.find_nucleus(path)
    R_ecwl = R # Nuclear radius in unit of electron Compton wave lenght
    R = R * Constants.ERCWL # Nuclear radius in fm
    r = np.linspace(Constants.r_min, Constants.r_max*R, Constants.r_points) # radius in fm
    pow_r2 = np.power(r, 2) 
    dr = r[1] - r[0]
    
    if (betatype == 'beta+') :
        Z_daughter = -(abs(Z_mother) - 1)
    elif (betatype == 'beta-') :
        Z_daughter = abs(Z_mother) + 1
    else : 
        Z_daughter = -(abs(Z_mother) - 1)
    
    # Harmonic oscillator parameters
    nui, nuf = NWF.calc_nu(R, abs(Z_mother), A, Constants.nu_method), NWF.calc_nu(R, abs(Z_daughter), A, Constants.nu_method)

    # I functions       
    I = IF.I(k, r, m, n, rho, Z_daughter, R)
    I_prime = np.gradient(I, dr)
    
    # ϕ functions
    psi_m12 = (2*K + 1 + 2*N) * I + r * I_prime
    psi_m34 = 2*N*I + r*I_prime
    psi_s12 = E0*R_ecwl + Constants.ALPHA * Z_daughter * Utilities.Ur(r, R)
    
    pre = np.sqrt(2/(2*Ji+1))/np.sqrt(2*K+1)
    mv, mm, ms = 0, 0, 0
    # Read the obtd file 
    useful_lines = Utilities.read_obtd_lines(path, K)
    #with open(path, newline='\n') as fichier_txt:
    #    useful_lines = [line.split() for line in fichier_txt if len(line.split()) == 6 and line.split()[0] == str(K)]
        
    for data in useful_lines:
        ki, ni = int(data[1]), int(data[3])
        kf, nf = int(data[2]), int(data[4])
        obtd = float(data[5])
        
        lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
        lni = abs(int(ki)) - 1 if ki < 0 else int(ki)
        
        gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
        gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions
        
        gf_gi_r2 = gf * gi * pow_r2
        ff_fi_r2 = ff * fi * pow_r2      
        gf_fi_r2 = gf * fi * pow_r2
        ff_gi_r2 = ff * gi * pow_r2
        
        # Vector part
        mv += ME.MVNKLs(N, K, K, 0, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z_daughter, R, gv) * obtd

        # Magnetic part
        fctm1 = gf_fi_r2 * np.power(r/R, K-1+2*N) * psi_m12 
        fctm2 = ff_gi_r2 * np.power(r/R, K-1+2*N) * psi_m12 
        fctm3 = gf_fi_r2 * np.power(r/R, K-1+2*N) * psi_m34
        fctm4 = ff_gi_r2 * np.power(r/R, K-1+2*N) * psi_m34
        
        """intm1 = simpson(fctm1, x=r)
        intm2 = simpson(fctm2, x=r)
        intm3 = simpson(fctm3, x=r)
        intm4 = simpson(fctm4, x=r)"""
        fcts = np.vstack([fctm1, fctm2, fctm3, fctm4])
        intm1, intm2, intm3, intm4 = Utilities.simpson_uniform_multi(fcts, dr)
        
        mm += (np.sqrt(K/(2*K+1)) * (-np.sign(ki)*Utilities.GKLs2(K, K-1, 1, kf, -ki)*intm1 + np.sign(kf)*Utilities.GKLs2(K, K-1, 1, -kf, ki)*intm2) 
               + np.sqrt((K+1)/(2*K+1)) * (-np.sign(ki)*Utilities.GKLs2(K, K+1, 1, kf, -ki)*intm3 + np.sign(kf)*Utilities.GKLs2(K, K+1, 1, -kf, ki)*intm4)
               ) * obtd 
        
        # Scalar part -- optional
        if Constants.fS != 0 : 
            fcts1 = gf_gi_r2 * I * psi_s12 * np.power(r/R, K+2*N)
            fcts2 = ff_fi_r2 * I * psi_s12 * np.power(r/R, K+2*N)

            ints1 = simpson(fcts1, x=r)
            ints2 = simpson(fcts2, x=r)
        
            ms += (-Utilities.GKLs2(K, L, s, kf, ki)*ints1 + np.sign(ki)*np.sign(kf)*Utilities.GKLs2(K, L, s, -kf, -ki)*ints2) * obtd     
        #################################################
           
    if (betatype == 'beta+') or (betatype == 'ec') :
        fvnkk0 = float(mv) + (pre * Constants.fM/R_ecwl * float(mm)) + (pre * Constants.fS/R_ecwl * float(ms))
    else :
        fvnkk0 = float(mv) + (pre * Constants.fM/R_ecwl * float(mm)) - (pre * Constants.fS/R_ecwl * float(ms))
    return fvnkk0

#################################################
#@profile
def FVNKK1(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, gv: float, E0: float, R: float, betatype, path): # Eq. 2.102c
    _, A, Z_mother, Ji, _, nucleus_name = Utilities.find_nucleus(path)
    R_ecwl = R # Nuclear radius in unit of electron Compton wave lenght
    R = R * Constants.ERCWL # Nuclear radius in fm
    r = np.linspace(Constants.r_min, Constants.r_max*R, Constants.r_points) # radius in fm
    pow_r2 = np.power(r, 2) 
    dr = r[1] - r[0]
    
    if (betatype == 'beta+') :
        Z_daughter = -(abs(Z_mother) - 1)
    elif (betatype == 'beta-') :
        Z_daughter = abs(Z_mother) + 1
    else : 
        Z_daughter = -(abs(Z_mother) - 1)
    
    # Harmonic oscillator parameters
    nui, nuf = NWF.calc_nu(R, abs(Z_mother), A, Constants.nu_method), NWF.calc_nu(R, abs(Z_daughter), A, Constants.nu_method)
    
    # I functions 
    I = np.array(IF.I(k, r, m, n, rho, Z_daughter, R))
    I_prime = np.gradient(I, dr)
    
    # ϕ functions      
    psi_m12 = (2*K + 1 + 2*N) * I + r * I_prime
    psi_m34 = 2*N * I + r * I_prime
    psi_m56 = E0 * R_ecwl + Constants.ALPHA * Z_daughter * Utilities.Ur(r, R)
  
    pre = np.sqrt(2/(2*Ji+1))/np.sqrt(2*K+1)               
    mv, mm = 0, 0
    # Read the obtd file
    useful_lines = Utilities.read_obtd_lines(path, K)
    #with open(path, newline='\n') as fichier_txt:
    #    useful_lines = [line.split() for line in fichier_txt if len(line.split()) == 6 and line.split()[0] == str(K)]
        
    for data in useful_lines:
        ki, ni = int(data[1]), int(data[3])
        kf, nf = int(data[2]), int(data[4])
        obtd = float(data[5])
                               
        lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
        lni = abs(int(ki)) - 1 if ki < 0 else int(ki)

        gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
        gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions
                
        gf_gi_r2 = gf * gi * pow_r2
        ff_fi_r2 = ff * fi * pow_r2
        gf_fi_r2 = gf * fi * pow_r2
        ff_gi_r2 = ff * gi * pow_r2
        
        # Vector part 
        mv += ME.MVNKLs(N, K, K, 1, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z_daughter, R, gv) * obtd

        # Magnetic part
        fctm1 = gf_gi_r2 * psi_m12 * np.power(r/R, K-1+2*N)
        fctm2 = ff_fi_r2 * psi_m12 * np.power(r/R, K-1+2*N)
        fctm3 = gf_gi_r2 * psi_m34 * np.power(r/R, K-2+2*N)
        fctm4 = ff_fi_r2 * psi_m34 * np.power(r/R, K-2+2*N)
        fctm5 = gf_fi_r2 * I * psi_m56 * np.power(r/R, K+2*N)
        fctm6 = ff_gi_r2 * I * psi_m56 * np.power(r/R, K+2*N)
        
        """intm1 = simpson(fctm1, x=r) 
        intm2 = simpson(fctm2, x=r)
        intm3 = simpson(fctm3, x=r)
        intm4 = simpson(fctm4, x=r)
        intm5 = simpson(fctm5, x=r)
        intm6 = simpson(fctm6, x=r)"""
        fcts = np.vstack([fctm1, fctm2, fctm3,fctm4, fctm5, fctm6])

        intm1, intm2, intm3, intm4, intm5, intm6 = Utilities.simpson_uniform_multi(fcts, dr)

        mm += ( np.sqrt((K+1)/(2*K+1))*(-Utilities.GKLs2(K, K-1, 1, kf, ki)*intm1 + np.sign(ki)*np.sign(kf) * Utilities.GKLs2(K, K-1, 1, -kf, -ki)*intm2) 
               - np.sqrt(K/(2*K+1))*(-Utilities.GKLs2(K, K+1, 1, kf, ki)*intm3 + np.sign(ki)*np.sign(kf) * Utilities.GKLs2(K, K+1, 1, -kf, -ki)*intm4)
               + (-np.sign(ki)*Utilities.GKLs2(K, K, 1, kf, -ki)*intm5 + np.sign(kf)*Utilities.GKLs2(K, K, 1, -kf, ki)*intm6) 
               ) * obtd
        #################################################

    if (betatype == 'beta+') or (betatype == 'ec') :
        fvnkk1 = float(mv) + pre * Constants.fM/(R_ecwl) * float(mm)
    else :
        fvnkk1 = float(mv) + pre * Constants.fM/(R_ecwl) * float(mm)
    return fvnkk1

#################################################
#@profile
def FVNKKm11(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, gv: float, E0: float, R: float, betatype, path): # Eq. 
    _, A, Z_mother, Ji, _, nucleus_name = Utilities.find_nucleus(path)
    R_ecwl = R # Nuclear radius in unit of electron Compton wave lenght
    R = R * Constants.ERCWL # Nuclear radius in fm
    r = np.linspace(Constants.r_min, Constants.r_max*R, Constants.r_points) # radius in fm
    pow_r2 = np.power(r, 2) 
    dr = r[1] - r[0]
    
    if (betatype == 'beta+') :
        Z_daughter = -(abs(Z_mother) - 1)
    elif (betatype == 'beta-') :
        Z_daughter = abs(Z_mother) + 1
    else : 
        Z_daughter = -(abs(Z_mother) - 1)
   
    # Harmonic oscillator parameters
    nui, nuf = NWF.calc_nu(R, abs(Z_mother), A, Constants.nu_method), NWF.calc_nu(R, abs(Z_daughter), A, Constants.nu_method)
    
    # I functions
    I = IF.I(k, r, m, n, rho, Z_daughter, R)
    I_prime = np.gradient(I, dr)
    
    # ϕ functions            
    psi_m12 = psi_s12 = 2*N*I + r*I_prime
    psi_m34 = (E0 * R_ecwl + Constants.ALPHA * Z_daughter * Utilities.Ur(r, R)) * I

    pre = np.sqrt(2/(2*Ji+1))/np.sqrt(2*K+1) 
    mv, mm, ms = 0, 0, 0
    # Read the obtd file
    useful_lines = Utilities.read_obtd_lines(path, K)
    #with open(path, newline='\n') as fichier_txt:
    #    useful_lines = [line.split() for line in fichier_txt if len(line.split()) == 6 and line.split()[0] == str(K)]
        
    for data in useful_lines:
        ki, ni = int(data[1]), int(data[3])
        kf, nf = int(data[2]), int(data[4])
        obtd = float(data[5])
         
        lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
        lni = abs(int(ki)) - 1 if ki < 0 else int(ki)

        gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
        gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions.
        
        gf_gi_r2 = gf * gi * pow_r2
        ff_fi_r2 = ff * fi * pow_r2
        gf_fi_r2 = gf * fi * pow_r2
        ff_gi_r2 = ff * gi * pow_r2
        
        # Vector part 
        mv += ME.MVNKLs(N, K, K-1, 1, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z_daughter, R, gv) * obtd

        # Magnetic part         
        fctm1 = gf_gi_r2 * np.power(r/R, K-2+2*N) * psi_m12
        fctm2 = ff_fi_r2 * np.power(r/R, K-2+2*N) * psi_m12
        fctm3 = gf_fi_r2 * np.power(r/R, K-1+2*N) * psi_m34
        fctm4 = ff_gi_r2 * np.power(r/R, K-1+2*N) * psi_m34
        
        """intm1 = simpson(fctm1, x=r)
        intm2 = simpson(fctm2, x=r)
        intm3 = simpson(fctm3, x=r)
        intm4 = simpson(fctm4, x=r)"""
        fcts = np.vstack([fctm1, fctm2, fctm3, fctm4])
        intm1, intm2, intm3, intm4 = Utilities.simpson_uniform_multi(fcts, dr)
        
        mm += (-np.sqrt((K+1)/(2*K+1)) * (-Utilities.GKLs2(K, K, 1, kf, ki)*intm1 + np.sign(kf)*np.sign(ki)*Utilities.GKLs2(K, K, 1, -kf, -ki)*intm2) 
               + (-np.sign(ki)*Utilities.GKLs2(K, K-1, 1, kf, -ki)*intm3 + np.sign(kf)*Utilities.GKLs2(K, K-1, 1, -kf, ki)*intm4)) * obtd 

        # Scalar part -- optional
        if Constants.fS != 0 :
            fcts1 = gf_gi_r2 * np.power(r/R, K-2+2*N) * psi_s12
            fcts2 = ff_fi_r2 * np.power(r/R, K-2+2*N) * psi_s12

            ints1 = simpson(fcts1, x=r)
            ints2 = simpson(fcts2, x=r)
        
            ms += np.sqrt(K/(2*K+1))*(-Utilities.GKLs2(K, K, 0, kf, ki)*ints1 + np.sign(ki)*np.sign(kf)*Utilities.GKLs2(K, K, 0, -kf, -ki)*ints2) * obtd 
        #################################################
                
    if (betatype == 'beta+') or (betatype == 'ec') :
        fvnkkm11 = -(float(mv) + pre * (Constants.fM/(R_ecwl) * float(mm) - Constants.fS/(R_ecwl) * float(ms)))
    else :
        fvnkkm11 = -(float(mv) + pre * (Constants.fM/(R_ecwl) * float(mm) + Constants.fS/(R_ecwl) * float(ms)))    
    return fvnkkm11
        
#################################################
# CVC Theory
#@profile
def FVNKKm11_cvc(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, gv: float, E0: float, R: float, betatype, path): # Eq. 32 (in NBD, 1970)
    _, A, Z_mother, Ji, _, nucleus_name = Utilities.find_nucleus(path)
    R_ecwl = R # Nuclear radius in unit of electron Compton wave lenght
    R = R * Constants.ERCWL # Nuclear radius in fm
    r = np.linspace(Constants.r_min, Constants.r_max*R, Constants.r_points) # radius in fm
    pow_r2 = np.power(r, 2) 
    dr = r[1] - r[0]
    
    if (betatype == 'beta+') :
        Z_daughter = -(abs(Z_mother) - 1)
    elif (betatype == 'beta-') :
        Z_daughter = abs(Z_mother) + 1
    else : 
        Z_daughter = -(abs(Z_mother) - 1)
    
    # Harmonic oscillator parameters
    nui, nuf = NWF.calc_nu(R, abs(Z_mother), A, Constants.nu_method), NWF.calc_nu(R, abs(Z_daughter), A, Constants.nu_method)
    
    # I functions 
    I = IF.I(k, r, m, n, rho, Z_daughter, R)
    I_prime = np.gradient(I, dr)
                
    # ϕ functions
    psi_m12 = (2*K+1+2*N)*I+r*I_prime
    psi_m34 = 2*N*I+r*I_prime
    psi_s12 = E0*R_ecwl + Constants.ALPHA*Z_daughter*Utilities.Ur(r, R)
    if (betatype == 'beta+') or (betatype == 'ec'):
        psi = (E0 + 2.53) * R_ecwl + Constants.ALPHA * Z_daughter * Utilities.Ur(r, R)
    else : 
        psi = (E0 - 2.53) * R_ecwl + Constants.ALPHA * Z_daughter * Utilities.Ur(r, R)
    
    prefactor = -np.sqrt(2/(2*Ji+1))/np.sqrt(2*K+1) * np.sqrt((2*K+1)/K) / (2*K+2*N+1)    
    mv, mm, ms = 0, 0, 0
    fvnkkm11 = 0
    # Read the obtd file
    useful_lines = Utilities.read_obtd_lines(path, K)
    #with open(path, newline='\n') as fichier_txt:
    #    useful_lines = [line.split() for line in fichier_txt if len(line.split()) == 6 and line.split()[0] == str(K)]
        
    for data in useful_lines:
        ki, ni = int(data[1]), int(data[3])
        kf, nf = int(data[2]), int(data[4])
        obtd = float(data[5])
         
        lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
        lni = abs(int(ki)) - 1 if ki < 0 else int(ki)

        gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
        gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions
        
        gf_gi_r2 = gf * gi * pow_r2
        ff_fi_r2 = ff * fi * pow_r2
        gf_fi_r2 = gf * fi * pow_r2
        ff_gi_r2 = ff * gi * pow_r2
        
        # Vector part        
        fctv1 = gf_gi_r2 * psi * I * np.power(r/R, K+2*N)
        fctv2 = ff_fi_r2 * psi * I * np.power(r/R, K+2*N)
        
        """intv1 = simpson(fctv1, x=r)
        intv2 = simpson(fctv2, x=r)"""

        # Magnetic part         
        fctm1 = gf_fi_r2 * np.power(r/R, K-1+2*N) * psi_m12
        fctm2 = ff_gi_r2 * np.power(r/R, K-1+2*N) * psi_m12
        fctm3 = gf_fi_r2 * np.power(r/R, K-1+2*N) * psi_m34
        fctm4 = ff_gi_r2 * np.power(r/R, K-1+2*N) * psi_m34
        
        """intm1 = simpson(fctm1, x=r)
        intm2 = simpson(fctm2, x=r)
        intm3 = simpson(fctm3, x=r)
        intm4 = simpson(fctm4, x=r)"""
        
        fcts = np.vstack([fctv1, fctv2, fctm1, fctm2, fctm3, fctm4])
        intv1, intv2, intm1, intm2, intm3, intm4 = Utilities.simpson_uniform_multi(fcts, dr)
        
        mv += (Utilities.GKLs2(K, K, 0, kf, ki) * intv1 + np.sign(kf)*np.sign(ki)*Utilities.GKLs2(K, K, 0, -kf, -ki) * intv2) * obtd
        mm += (np.sqrt(K/(2*K+1))* (-np.sign(ki)*Utilities.GKLs2(K, K-1, 1, kf, -ki)*intm1 + np.sign(kf)*Utilities.GKLs2(K, K-1, 1, -kf, ki)*intm2) 
               + np.sqrt((K+1)/(2*K+1))* (-np.sign(ki)*Utilities.GKLs2(K, K+1, 1, kf, -ki)*intm3 + np.sign(kf)*Utilities.GKLs2(K, K+1, 1, -kf, ki)*intm4)) * obtd 

        # Scalar part -- optional
        if Constants.fS != 0 :
            fcts1 = gf_gi_r2 * np.power(r/R, K+2*N) * I * psi_s12
            fcts2 = ff_fi_r2 * np.power(r/R, K+2*N) * I * psi_s12

            ints1 = simpson(fcts1, x=r)
            ints2 = simpson(fcts2, x=r)
        
            ms += (-Utilities.GKLs2(K, K, 0, kf, ki)*ints1 + np.sign(ki)*np.sign(kf)*Utilities.GKLs2(K, K, 0, -kf, -ki)*ints2) * obtd
        #################################################
        if N == 0:        
            fvnkkm11 = prefactor * (gv * mv + Constants.fM/(R_ecwl) * mm + Constants.fS/(R_ecwl) * ms)     
        else :
            fvnkkm11 = prefactor * (gv * mv + Constants.fM/(R_ecwl) * mm + Constants.fS/(R_ecwl) * ms) - np.sqrt((K+1)/K) * 2*N/(2*K+1+2*N) * FVNKKp11(N-1, K, K+1, s, k, m, n, rho, gv, E0, R, betatype, path)
    return fvnkkm11

#################################################
#@profile
def FVNKKp11(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, gv: float, E0: float, R: float, betatype, path): # Eq. 
    _, A, Z_mother, Ji, _, nucleus_name = Utilities.find_nucleus(path)
    R_ecwl = R # Nuclear radius in unit of electron Compton wave lenght
    R = R * Constants.ERCWL # Nuclear radius in fm
    r = np.linspace(Constants.r_min, Constants.r_max*R, Constants.r_points) # radius in fm
    pow_r2 = np.power(r, 2) 
    dr = r[1] - r[0]
    
    if (betatype == 'beta+') :
        Z_daughter = -(abs(Z_mother) - 1)
    elif (betatype == 'beta-') :
        Z_daughter = abs(Z_mother) + 1
    else : 
        Z_daughter = -(abs(Z_mother) - 1)
    
    # Harmonic oscillator parameters
    nui, nuf = NWF.calc_nu(R, abs(Z_mother), A, Constants.nu_method), NWF.calc_nu(R, abs(Z_daughter), A, Constants.nu_method)
    
    # I functions 
    I = IF.I(k, r, m, n, rho, Z_daughter, R)
    I_prime = np.gradient(I, dr)
    
    # ϕ functions
    psi_m12 = psi_s12 = (2*K+3+2*N)*I + r*I_prime
    psi_m34 = (E0*R_ecwl + Constants.ALPHA*Z_daughter*Utilities.Ur(r, R)) * I
              
    pre = np.sqrt(2/(2*Ji+1))/np.sqrt(2*K+1)
    mv, mm, ms = 0, 0, 0
    fvnkkp11 = 0
    # Read the obtd file
    useful_lines = Utilities.read_obtd_lines(path, K)
    #with open(path, newline='\n') as fichier_txt:
    #    useful_lines = [line.split() for line in fichier_txt if len(line.split()) == 6 and line.split()[0] == str(K)]
    
    for data in useful_lines:
        ki, ni = int(data[1]), int(data[3])
        kf, nf = int(data[2]), int(data[4])
        obtd = float(data[5])
         
        lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
        lni = abs(int(ki)) - 1 if ki < 0 else int(ki)

        gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
        gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions
        
        gf_gi_r2 = gf * gi * pow_r2
        ff_fi_r2 = ff * fi * pow_r2
        gf_fi_r2 = gf * fi * pow_r2
        ff_gi_r2 = ff * gi * pow_r2
        
        # Vectoriel part 
        mv += ME.MVNKLs(N, K, K+1, 1, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z_daughter, R, gv) * obtd

        # Magnetic part        
        fctm1 = gf_gi_r2 * np.power(r/R, K+2*N) * psi_m12
        fctm2 = ff_fi_r2 * np.power(r/R, K+2*N) * psi_m12
        fctm3 = gf_fi_r2 * np.power(r/R, K+1+2*N) * psi_m34
        fctm4 = ff_gi_r2 * np.power(r/R, K+1+2*N) * psi_m34
        
        """intm1 = simpson(fctm1, x=r)
        intm2 = simpson(fctm2, x=r)
        intm3 = simpson(fctm3, x=r)
        intm4 = simpson(fctm4, x=r)"""
        fcts = np.vstack([fctm1, fctm2, fctm3, fctm4])
        intm1, intm2, intm3, intm4 = Utilities.simpson_uniform_multi(fcts, dr)
        
        mm += (np.sqrt(K/(2*K+1)) * (-Utilities.GKLs2(K, K, 1, kf, ki)*intm1 + np.sign(kf)*np.sign(ki)*Utilities.GKLs2(K, K, 1, -kf, -ki)*intm2) 
               + (-np.sign(ki)*Utilities.GKLs2(K, K+1, 1, kf, -ki)*intm3 + np.sign(kf)*Utilities.GKLs2(K, K+1, 1, -kf, ki)*intm4)) * obtd
        
        # Scalar part -- optional
        if Constants.fS != 0:
            fcts1 = gf_gi_r2 * np.power(r/R, K+2*N) * psi_s12
            fcts2 = ff_fi_r2 * np.power(r/R, K+2*N) * psi_s12

            ints1 = simpson(fcts1, x=r)
            ints2 = simpson(fcts2, x=r)   
        
            ms += np.sqrt((K+1)/(2*K+1)) * (-Utilities.GKLs2(K, K, 0, kf, ki)*ints1 + np.sign(ki)*np.sign(kf)*Utilities.GKLs2(K, K, 0, -kf, -ki)*ints2) * obtd
        #################################################

    if (betatype == 'beta+') or (betatype == 'ec') :
        fvnkkp11 = -(float(mv) + pre * (Constants.fM/(R_ecwl) * float(mm) - Constants.fS/(R_ecwl) * float(ms)))
    else :
        fvnkkp11 = -(float(mv) + pre * (Constants.fM/(R_ecwl) * float(mm) + Constants.fS/(R_ecwl) * float(ms)))
    
    return fvnkkp11 

################################################# 

#################################################
# CVC Theory
#@profile
def FVNKKp11_cvc(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, gv: float, E0: float, R: float, betatype, path): # Eq. 31 (in NBD, 1970)
    _, A, Z_mother, Ji, _, nucleus_name = Utilities.find_nucleus(path)
    R_ecwl = R # Nuclear radius in unit of electron Compton wave lenght
    R = R * Constants.ERCWL # Nuclear radius in fm
    r = np.linspace(Constants.r_min, Constants.r_max*R, Constants.r_points) # radius in fm
    pow_r2 = np.power(r, 2) 
    dr = r[1] - r[0]
    N = N + 1
    
    if (betatype == 'beta+') :
        Z_daughter = -(abs(Z_mother) - 1)
    elif (betatype == 'beta-') :
        Z_daughter = abs(Z_mother) + 1
    else : 
        Z_daughter = -(abs(Z_mother) - 1)
    
    # Harmonic oscillator parameters
    nui, nuf = NWF.calc_nu(R, abs(Z_mother), A, Constants.nu_method), NWF.calc_nu(R, abs(Z_daughter), A, Constants.nu_method)
    
    # I functions 
    I = IF.I(k, r, m, n, rho, Z_daughter, R)
    I_prime = np.gradient(I, dr)
    
    # ϕ functions
    psi_m12 = (2*K+1+2*N)*I+r*I_prime
    psi_m34 = 2*N*I+r*I_prime
    psi_s12 = E0*R_ecwl + Constants.ALPHA*Z_daughter*Utilities.Ur(r, R)                   
    if (betatype == 'beta+') or (betatype == 'ec'):
        psi = (E0 + 2.53) * R_ecwl + Constants.ALPHA * Z_daughter * Utilities.Ur(r, R)
    else : 
        psi = (E0 - 2.53) * R_ecwl + Constants.ALPHA * Z_daughter * Utilities.Ur(r, R)
                    
    prefactor = np.sqrt(2/(2*Ji+1))/np.sqrt(2*K+1) * 1/(2*N) * np.sqrt((2*K+1)/(K+1)) 
    mv, mm, ms = 0, 0, 0
    fvnkkp11 = 0
    # Read the obtd file
    useful_lines = Utilities.read_obtd_lines(path, K)
    #with open(path, newline='\n') as fichier_txt:
    #    useful_lines = [line.split() for line in fichier_txt if len(line.split()) == 6 and line.split()[0] == str(K)]
    
    for data in useful_lines:
        ki, ni = int(data[1]), int(data[3])
        kf, nf = int(data[2]), int(data[4])
        obtd = float(data[5])
         
        lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
        lni = abs(int(ki)) - 1 if ki < 0 else int(ki)

        gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
        gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions
        
        gf_gi_r2 = gf * gi * pow_r2
        ff_fi_r2 = ff * fi * pow_r2
        gf_fi_r2 = gf * fi * pow_r2
        ff_gi_r2 = ff * gi * pow_r2
        
        # Vector part        
        fctv1 = gf_gi_r2 * np.power(r/R, K+2*N) * I * psi
        fctv2 = ff_fi_r2 * np.power(r/R, K+2*N) * I * psi

        """intv1 = simpson(fctv1, x=r)
        intv2 = simpson(fctv2, x=r)"""

        # Magnetic part        
        fctm1 = gf_fi_r2 * np.power(r/R, K-1+2*N) * psi_m12 * psi
        fctm2 = ff_gi_r2 * np.power(r/R, K-1+2*N) * psi_m12 * psi
        fctm3 = gf_fi_r2 * np.power(r/R, K-1+2*N) * psi_m34 * psi
        fctm4 = ff_gi_r2 * np.power(r/R, K-1+2*N) * psi_m34 * psi
        
        """intm1 = simpson(fctm1, x=r)
        intm2 = simpson(fctm2, x=r)
        intm3 = simpson(fctm3, x=r)
        intm4 = simpson(fctm4, x=r)"""
        
        fcts = np.vstack([fctv1, fctv2, fctm1, fctm2, fctm3, fctm4])
        intv1, intv2, intm1, intm2, intm3, intm4 = Utilities.simpson_uniform_multi(fcts, dr)
        
        mv += (Utilities.GKLs2(K, K, 0, kf, ki) * intv1 + np.sign(kf)*np.sign(ki)*Utilities.GKLs2(K, K, 0, -kf, -ki) * intv2) * obtd
        mm += (np.sqrt(K/(2*K+1)) * (-np.sign(ki)*Utilities.GKLs2(K, K-1, 1, kf, -ki)*intm1 + np.sign(kf)*Utilities.GKLs2(K, K-1, 1, -kf, ki)*intm2) 
               + np.sqrt((K+1)/(2*K+1)) * (-np.sign(ki)*Utilities.GKLs2(K, K+1, 1, kf, -ki)*intm3 + np.sign(kf)*Utilities.GKLs2(K, K+1, 1, -kf, ki)*intm4)) * obtd

        # Scalar part -- optional
        if Constants.fS != 0:
            fcts1 = gf_gi_r2 * np.power(r/R, K+2*N) * I * psi_s12 * psi
            fcts2 = ff_fi_r2 * np.power(r/R, K+2*N) * I * psi_s12 * psi

            ints1 = simpson(fcts1, x=r)
            ints2 = simpson(fcts2, x=r)   
        
            ms += (-Utilities.GKLs2(K, K, 0, kf, ki)*ints1 + np.sign(ki)*np.sign(kf)*Utilities.GKLs2(K, K, 0, -kf, -ki)*ints2) * obtd
        #################################################

    if K == 0 :      
        fvnkkp11 = prefactor * (gv * mv + Constants.fM/(R_ecwl) * mm + Constants.fS/(R_ecwl) * ms)
    else :
        fvnkkp11 = prefactor * (gv * mv + Constants.fM/(R_ecwl) * mm + Constants.fS/(R_ecwl) * ms + (2*K+1+2*N)*np.sqrt(K/(2*K+1)) * FVNKKm11(N, K, K-1, s, k, m, n, rho, gv, E0, R, betatype, path) )
    
    return fvnkkp11 
#################################################    
##@profile
def FANKK0(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, ga: float, E0: float, R: float, betatype, path): # Eq. 2.102b
    _, A, Z_mother, Ji, _, nucleus_name = Utilities.find_nucleus(path)
    R_ecwl = R # Nuclear radius in unit of electron Compton wave lenght
    R = R * Constants.ERCWL # Nuclear radius in fm
    r = np.linspace(Constants.r_min, Constants.r_max*R, Constants.r_points) # radius in fm
    pow_r2 = np.power(r, 2) 
    dr = r[1] - r[0]
    
    if (betatype == 'beta+') :
        Z_daughter = -(abs(Z_mother) - 1)
    elif (betatype == 'beta-') :
        Z_daughter = abs(Z_mother) + 1
    else : 
        Z_daughter = -(abs(Z_mother) - 1)
    
    # Harmonic oscillator parameters
    nui, nuf = NWF.calc_nu(R, abs(Z_mother), A, Constants.nu_method), NWF.calc_nu(R, abs(Z_daughter), A, Constants.nu_method)
    
    # I functions 
    I = IF.I(k, r, m, n, rho, Z_daughter, R)
    I_prime = np.gradient(I, dr)
    
    # ϕ functions
    psi_t12 = (2*K+1+2*N)*I+r*I_prime
    psi_t34 = 2*N*I+r*I_prime
    psi_p12 = E0*R_ecwl + Constants.ALPHA*Z_daughter*Utilities.Ur(r, R)
 
    pre = np.sqrt(2/(2*Ji+1))/np.sqrt(2*K+1)
    ma, mt, mp = 0, 0, 0
    # Read the obtd file
    useful_lines = Utilities.read_obtd_lines(path, K)
    #with open(path, newline='\n') as fichier_txt:
    #    useful_lines = [line.split() for line in fichier_txt if len(line.split()) == 6 and line.split()[0] == str(K)]
                
    for data in useful_lines:
        ki, ni = int(data[1]), int(data[3])
        kf, nf = int(data[2]), int(data[4])
        obtd = float(data[5])
         
        lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
        lni = abs(int(ki)) - 1 if ki < 0 else int(ki)

        gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
        gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions
        
        gf_gi_r2 = gf * gi * pow_r2
        ff_fi_r2 = ff * fi * pow_r2
        gf_fi_r2 = gf * fi * pow_r2
        ff_gi_r2 = ff * gi * pow_r2
        
        # Axial part
        ma += ME.MANKLs(N, K, L, 0, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z_daughter, R, ga) * obtd
        
        # Tensor part -- optional
        if Constants.fT != 0 :       
            fctt1 = gf_gi_r2 * np.power(r/R, K-1+2*N) * psi_t12
            fctt2 = ff_fi_r2 * np.power(r/R, K-1+2*N) * psi_t12
            fctt3 = gf_gi_r2 * np.power(r/R, K-1+2*N) * psi_t34
            fctt4 = ff_fi_r2 * np.power(r/R, K-1+2*N) * psi_t34
        
            intt1 = simpson(fctt1, x=r)
            intt2 = simpson(fctt2, x=r)
            intt3 = simpson(fctt3, x=r)
            intt4 = simpson(fctt4, x=r)
            
            mt += - (np.sqrt(K/(2*K+1))*(-Utilities.GKLs2(K, K-1, 1, kf, ki)*intt1 + np.sign(ki)*np.sign(kf) * Utilities.GKLs2(K, K-1, 1, -kf, -ki)*intt2) 
                    + np.sqrt((K+1)/(2*K+1))*(-Utilities.GKLs2(K, K+1, 1, kf, ki)*intt3 + np.sign(ki)*np.sign(kf) * Utilities.GKLs2(K, K+1, 1, -kf, -ki)*intt4) ) * obtd
        
        # Pseudo-scalar part -- optional
        if Constants.fP != 0 : 
            fctp1 = gf_fi_r2 * np.power(r/R, K+2*N) * I * psi_p12
            fctp2 = ff_fi_r2 * np.power(r/R, K+2*N) * I * psi_p12
        
            intp1 = simpson(fctp1, x=r)
            intp2 = simpson(fctp2, x=r)
            
            mp += - (-np.sign(ki)*Utilities.GKLs2(K, L, 0, kf, -ki)*intp1 + np.sign(kf)*Utilities.GKLs2(K, L, 0, -kf, ki)*intp2) * obtd
        #################################################

    if (betatype == 'beta+') :
        fankk0 = - float(ma) - pre * (Constants.fT/(R_ecwl) * float(mt) - Constants.fP/(R_ecwl) * float(mp))
    else :
        fankk0 = float(ma) + pre * Constants.fT/(R_ecwl) * float(mt) - pre * Constants.fP/(R_ecwl) * float(mp)
    return fankk0

#################################################
def FANKK1(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, ga: float, E0: float, R: float, betatype, path): # Eq. 2.102d
    _, A, Z_mother, Ji, _, nucleus_name = Utilities.find_nucleus(path)
    R_ecwl = R # Nuclear radius in unit of electron Compton wave lenght
    R = R * Constants.ERCWL # Nuclear radius in fm
    r = np.linspace(Constants.r_min, Constants.r_max*R, Constants.r_points) # radius in fm
    pow_r2 = np.power(r, 2) 
    dr = r[1] - r[0]
    
    if (betatype == 'beta+') :
        Z_daughter = -(abs(Z_mother) - 1)
    elif (betatype == 'beta-') :
        Z_daughter = abs(Z_mother) + 1
    else : 
        Z_daughter = -(abs(Z_mother) - 1)
    
    # Harmonic oscillator parameters
    nui, nuf = NWF.calc_nu(R, abs(Z_mother), A, Constants.nu_method), NWF.calc_nu(R, abs(Z_daughter), A, Constants.nu_method)
    
    # I functions 
    I = IF.I(k, r, m, n, rho, Z_daughter, R)
    I_prime = np.gradient(I, dr)
    
    # ϕ functions
    psi_t12 = (2*K+1+2*N)*I+r*I_prime
    psi_t34 = 2*N*I+r*I_prime
    psi_t56 = E0*R_ecwl + Constants.ALPHA*Z_daughter * Utilities.Ur(r, R)
    
    pre = np.sqrt(2/(2*Ji+1))/np.sqrt(2*K+1)               
    ma, mt = 0, 0
    # Read the obtd file
    useful_lines = Utilities.read_obtd_lines(path, K)
    #with open(path, newline='\n') as fichier_txt:
    #    useful_lines = [line.split() for line in fichier_txt if len(line.split()) == 6 and line.split()[0] == str(K)]
                
    for data in useful_lines:
        ki, ni = int(data[1]), int(data[3])
        kf, nf = int(data[2]), int(data[4])
        obtd = float(data[5])
         
        lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
        lni = abs(int(ki)) - 1 if ki < 0 else int(ki)

        gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
        gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions
        
        gf_gi_r2 = gf * gi * pow_r2
        ff_fi_r2 = ff * fi * pow_r2
        gf_fi_r2 = gf * fi * pow_r2
        ff_gi_r2 = ff * gi * pow_r2
        
        # Axial part
        ma += ME.MANKLs(N, K, L, 1, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z_daughter, R, ga) * obtd 
        
        # Tensor part -- optional
        if Constants.fT != 0:
            fctt1 = gf_fi_r2 * np.power(r/R, K-1+2*N) * psi_t12
            fctt2 = ff_gi_r2 * np.power(r/R, K-1+2*N) * psi_t12
            fctt3 = gf_fi_r2 * np.power(r/R, K-1+2*N) * psi_t34
            fctt4 = ff_gi_r2 * np.power(r/R, K-1+2*N) * psi_t34
            fctt5 = gf_gi_r2 * np.power(r/R, K+2*N) * I * psi_t56
            fctt6 = ff_fi_r2 * np.power(r/R, K+2*N) * I * psi_t56

            intt1 = simpson(fctt1, x=r)
            intt2 = simpson(fctt2, x=r)
            intt3 = simpson(fctt3, x=r)
            intt4 = simpson(fctt4, x=r)
            intt5 = simpson(fctt5, x=r)
            intt6 = simpson(fctt6, x=r)
        
            mt += -(np.sqrt((K+1)/(2*K+1))*(-np.sign(ki)*Utilities.GKLs2(K, K-1, 1, kf, -ki)*intt1 + np.sign(kf)*Utilities.GKLs2(K, K-1, 1, -kf, ki)*intt2) 
                    - np.sqrt(K/(2*K+1))*(-np.sign(ki)*Utilities.GKLs2(K, K+1, 1, kf, -ki)*intt3 + np.sign(kf)*Utilities.GKLs2(K, K+1, 1, -kf, ki)*intt4) 
                    + (-Utilities.GKLs2(K, K, 1, kf, ki)*intt5 + np.sign(ki)*np.sign(kf)*Utilities.GKLs2(K, K, 1, -kf, -ki)*intt6)) * obtd
        #################################################
   
    if (betatype == 'beta+') :
        fankk1 = -float(ma) - pre * Constants.fT/(R_ecwl) * float(mt)
    else :
        fankk1 = float(ma) + pre * Constants.fT/(R_ecwl) * float(mt)
    return fankk1

#################################################    
def FANKKm11(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, ga: float, E0: float, R: float, betatype, path): # Eq. 2.102f   
    _, A, Z_mother, Ji, _, nucleus_name = Utilities.find_nucleus(path)
    R_ecwl = R # Nuclear radius in unit of electron Compton wave lenght
    R = R * Constants.ERCWL # Nuclear radius in fm
    r = np.linspace(Constants.r_min, Constants.r_max*R, Constants.r_points) # radius in fm
    pow_r2 = np.power(r, 2) 
    dr = r[1] - r[0]
    
    if (betatype == 'beta+') :
        Z_daughter = -(abs(Z_mother) - 1)
    elif (betatype == 'beta-') :
        Z_daughter = abs(Z_mother) + 1
    else : 
        Z_daughter = -(abs(Z_mother) - 1)
    
    # Harmonic oscillator parameters
    nui, nuf = NWF.calc_nu(R, abs(Z_mother), A, Constants.nu_method), NWF.calc_nu(R, abs(Z_daughter), A, Constants.nu_method)
    
    # I functions 
    I = IF.I(k, r, m, n, rho, Z_daughter, R)
    I_prime = np.gradient(I, dr)
    
    # ϕ functions
    psi_t12 = 2.0*N*I+r*I_prime
    psi_t34 = E0*R_ecwl + Constants.ALPHA*Z_daughter * Utilities.Ur(r, R)
    
    pre = np.sqrt(2/(2*Ji+1))/np.sqrt(2*K+1)                  
    ma, mt, mp = 0, 0, 0
    # Read the obtd file
    useful_lines = Utilities.read_obtd_lines(path, K)
    #with open(path, newline='\n') as fichier_txt:
    #    useful_lines = [line.split() for line in fichier_txt if len(line.split()) == 6 and line.split()[0] == str(K)]
                
    for data in useful_lines:
        ki, ni = int(data[1]), int(data[3])
        kf, nf = int(data[2]), int(data[4])
        obtd = float(data[5])
         
        lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
        lni = abs(int(ki)) - 1 if ki < 0 else int(ki)
        jf = lnf + 0.5 if kf < 0 else lnf - 0.5
        ji = lni + 0.5 if ki < 0 else lni - 0.5

        gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
        gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions
        
        gf_gi_r2 = gf * gi * pow_r2
        ff_fi_r2 = ff * fi * pow_r2
        gf_fi_r2 = gf * fi * pow_r2
        ff_gi_r2 = ff * gi * pow_r2
        
        # Axial part
        ma += ME.MANKLs(N, K, K-1, s, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z_daughter, R, ga) * obtd
        #print(" K :", K, "L :", L, "i :", ni, lni, ji, "f :", nf, lnf, jf, "MA :", ME.MANKLs(N, K, L, s, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z_daughter, R, ga) * obtd) if K == 1 else None
        # Tensor part -- optional
        if Constants.fT != 0:
            fctt1 = gf_fi_r2 * np.power(r/R, K-2+2*N) * psi_t12
            fctt2 = ff_gi_r2 * np.power(r/R, K-2+2*N) * psi_t12
            fctt3 = gf_gi_r2 * np.power(r/R, K-1+2*N) * I * psi_t34
            fctt4 = ff_fi_r2 * np.power(r/R, K-1+2*N) * I * psi_t34
        
            intt1 = simpson(fctt1, x=r)
            intt2 = simpson(fctt2, x=r)
            intt3 = simpson(fctt3, x=r)
            intt4 = simpson(fctt4, x=r)
        
            mt += -(-np.sqrt((K+1)/(2*K+1))*(-np.sign(ki)*Utilities.GKLs2(K, K, 1, kf, -ki)*intt1 + np.sign(kf)*Utilities.GKLs2(K, K, 1, -kf, ki)*intt2) 
                    + (-Utilities.GKLs2(K, K-1, 1, kf, ki)*intt3 + np.sign(ki)*np.sign(kf)*Utilities.GKLs2(K, K-1, 1, -kf, -ki)*intt4) ) * obtd
        
        # Pseudo-scalar part -- optional
        if Constants.fP != 0 :
            fctp1 = gf_fi_r2 * np.power(r/R, K-2+2*N) * psi_t12
            fctp2 = ff_gi_r2 * np.power(r/R, K-2+2*N) * psi_t12

            intp1 = simpson(fctp1, x=r)
            intp2 = simpson(fctp2, x=r)
        
            mp += np.sqrt(K/(2*K+1)) * (-np.sign(ki)*Utilities.GKLs2(K, K, 0, kf, -ki)*intp1 + np.sign(kf)*Utilities.GKLs2(K, K, 0, -kf, ki)*intp2) * obtd
        #################################################

    if (betatype == 'beta+') :
        fankkm11 = -(-float(ma) - pre * (Constants.fT/(R_ecwl) * float(mt) + Constants.fP/(R_ecwl) * float(mp)))
    else :
        fankkm11 = -(float(ma) + pre * Constants.fT/(R_ecwl) * float(mt) + pre * Constants.fP/(R_ecwl) * float(mp))
    return fankkm11

#################################################    
def FANKKp11(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, ga: float, E0: float, R: float, betatype, path): # Eq. 2.102h
    _, A, Z_mother, Ji, _, nucleus_name = Utilities.find_nucleus(path)
    R_ecwl = R # Nuclear radius in unit of electron Compton wave lenght
    R = R * Constants.ERCWL # Nuclear radius in fm
    r = np.linspace(Constants.r_min, Constants.r_max*R, Constants.r_points) # radius in fm
    pow_r2 = np.power(r, 2) 
    dr = r[1] - r[0]
    
    if (betatype == 'beta+') :
        Z_daughter = -(abs(Z_mother) - 1)
    elif (betatype == 'beta-') :
        Z_daughter = abs(Z_mother) + 1
    else : 
        Z_daughter = -(abs(Z_mother) - 1)
    
    # Harmonic oscillator parameters
    nui, nuf = NWF.calc_nu(R, abs(Z_mother), A, Constants.nu_method), NWF.calc_nu(R, abs(Z_daughter), A, Constants.nu_method)
    
    # I functions 
    I = IF.I(k, r, m, n, rho, Z_daughter, R)
    I_prime = np.gradient(I, dr)
    
    # ϕ functions
    psi_t12 = (2*K+3+2*N)*I+r*I_prime
    psi_t34 = E0*R_ecwl + Constants.ALPHA*Z_daughter * Utilities.Ur(r, R)
    
    pre = np.sqrt(2/(2*Ji+1))/np.sqrt(2*K+1)                 
    ma, mt, mp = 0, 0, 0
    # Read the obtd file
    useful_lines = Utilities.read_obtd_lines(path, K)
    #with open(path, newline='\n') as fichier_txt:
    #    useful_lines = [line.split() for line in fichier_txt if len(line.split()) == 6 and line.split()[0] == str(K)]
                
    for data in useful_lines:
        ki, ni = int(data[1]), int(data[3])
        kf, nf = int(data[2]), int(data[4])
        obtd = float(data[5])
         
        lnf = abs(int(kf)) - 1 if kf < 0 else int(kf)
        lni = abs(int(ki)) - 1 if ki < 0 else int(ki)

        gf, ff = NWF.NWF(nf, kf, nuf, r) # Large and small final nuclear wave functions
        gi, fi = NWF.NWF(ni, ki, nui, r) # Large and small initial nuclear wave functions
        
        gf_gi_r2 = gf * gi * pow_r2
        ff_fi_r2 = ff * fi * pow_r2
        gf_fi_r2 = gf * fi * pow_r2
        ff_gi_r2 = ff * gi * pow_r2
        
        # Axial part
        ma += ME.MANKLs(N, K, L, s, k, m, n, rho, ki, kf, ni, nf, nui, nuf, Ji, r, A, Z_daughter, R, ga) * obtd
        
        # Tensor part -- optional
        if Constants.fT != 0:
            fctt1 = gf_fi_r2 * np.power(r/R, K+2*N) * psi_t12
            fctt2 = ff_gi_r2 * np.power(r/R, K+2*N) * psi_t12
            fctt3 = gf_gi_r2 * np.power(r/R, K+1+2*N) * I * psi_t34
            fctt4 = ff_fi_r2 * np.power(r/R, K+1+2*N) * I * psi_t34
        
            intt1 = simpson(fctt1, x=r)
            intt2 = simpson(fctt2, x=r)
            intt3 = simpson(fctt3, x=r)
            intt4 = simpson(fctt4, x=r)
            
            mt += -(np.sqrt(K/(2*K+1))*(-np.sign(ki)*Utilities.GKLs2(K, K, 1, kf, -ki)*intt1 + np.sign(kf)*Utilities.GKLs2(K, K, 1, -kf, ki)*intt2) 
                    + (-Utilities.GKLs2(K, K+1, 1, kf, ki)*intt3 + np.sign(ki)*np.sign(kf)*Utilities.GKLs2(K, K+1, 1, -kf, -ki)*intt4)) * obtd
        
        # Pseudo-scalar part -- optional
        if Constants.fP != 0:
            fctp1 = gf_fi_r2 * np.power(r/R, K+2*N) * psi_t12
            fctp2 = ff_gi_r2 * np.power(r/R, K+2*N) * psi_t12
  
            intp1 = simpson(fctp1, x=r)
            intp2 = simpson(fctp2, x=r)
            
            mp += np.sqrt((K+1)/(2*K+1))*(-np.sign(ki)*Utilities.GKLs2(K, K, 0, kf, -ki)*intp1 + np.sign(kf)*Utilities.GKLs2(K, K, 0, -kf, ki)*intp2) * obtd
        #################################################
               
    if (betatype == 'beta+') :
        fankkp11 = -(-float(ma) - pre * (Constants.fT/(R_ecwl) * float(mt) + Constants.fP/(R_ecwl) * float(mp)))
    else :
        fankkp11 = -(float(ma) + pre * Constants.fT/(R_ecwl) * float(mt) + pre * Constants.fP/(R_ecwl) * float(mp))
    return fankkp11

#################################################    
def FVNKLs(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, gv: float, E0: float, R: float, cvc, betatype, path):
    if (s==0) :
        L = K
        FVNKLs = FVNKK0(N, K, L, s, k, m, n, rho, gv, E0, R, betatype, path)
    elif (s==1) :
        if (L==K) :
            FVNKLs = FVNKK1(N, K, L, s, k, m, n, rho, gv, E0, R, betatype, path)
        elif (L==K-1) :
            if cvc and (N==0) :
                FVNKLs = FVNKKm11_cvc(N, K, L, s, k, m, n, rho, gv, E0, R, betatype, path)
            else :
                FVNKLs = FVNKKm11(N, K, L, s, k, m, n, rho, gv, E0, R, betatype, path)
        elif (L==K+1) :
            if cvc and (K==0) :
                FVNKLs = FVNKKp11_cvc(N, K, L, s, k, m, n, rho, gv, E0, R, betatype, path)
            else :
                FVNKLs = FVNKKp11(N, K, L, s, k, m, n, rho, gv, E0, R, betatype, path)
    return FVNKLs

def FANKLs(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, ga: float, E0: float, R: float, betatype, path):
    if (s==0) :
        L = K
        FANKLs = FANKK0(N, K, L, s, k, m, n, rho, ga, E0, R, betatype, path)
    elif (s==1) :
        if (L==K) :
            FANKLs = FANKK1(N, K, L, s, k, m, n, rho, ga, E0, R, betatype, path)
        elif (L==K-1) :
            FANKLs = FANKKm11(N, K, L, s, k, m, n, rho, ga, E0, R, betatype, path)
        elif (L==K+1) :
            FANKLs = FANKKp11(N, K, L, s, k, m, n, rho, ga, E0, R, betatype, path)
    return FANKLs

_FN_cache = {}  
def FNKLs(N: int, K: int, L: int, s: int, k: int, m: int, n: int, rho: int, gv: float, ga: float, E0: float, R: float, cvc, betatype, path, experimental_FF, experimental_FF_mode):
    #
    key = (N, K, L, s, k, m, n, rho)#, gv, ga, E0, R, betatype, experimental_FF_mode)
    if key in _FN_cache:
        #print("in cache")
        return _FN_cache[key]
    
    #
    if experimental_FF_mode in ("mix", "exp"):
        if experimental_FF is not None:

            search_key_full = (N, K, L, s, k, m, n, rho)

            # 1) priorité aux correspondances exactes (N,K,L,s,k,m,n,rho)
            for (current, *rest), value in experimental_FF.items():
                if tuple(rest) == search_key_full:
                    if (betatype == "ec") and (current == "A"):
                        return -value
                    else:
                        return value

            # 2) si rho == 0 : accepter une entrée ayant même (N,K,L,s) et rho==0,
            #    indépendamment des valeurs k,m,n stockées dans experimental_FF
            if rho == 0:
                for (current, *rest), value in experimental_FF.items():
                    # rest est attendu comme (N,K,L,s,k,m,n,rho)
                    if len(rest) >= 8:
                        N_e, K_e, L_e, s_e, k_e, m_e, n_e, rho_e = rest[:8]
                        if (N_e, K_e, L_e, s_e) == (N, K, L, s) and rho_e == 0:
                            if (betatype == "ec") and (current == "A"):
                                return -value
                            else:
                                return value
                    else:
                        # si format inattendu, on ignore cette entrée (sécurité)
                        continue

            # si on n'a rien trouvé
            if experimental_FF_mode == "mix":
                pass  # continuer en mode théorique
            elif experimental_FF_mode == "exp":
                return 0
    
    elif experimental_FF_mode == "theo":
        pass  # continuer en mode théorique
    else :
        pass
    #   
    _, _, _, _, dJ, _ = Utilities.find_nucleus(path)
    FNKLs = 0
    if dJ[0] == '-' :
        dJ = -1
    else :
        dJ = +1  
    # 
    
    if dJ == (-1)**(K+1):
        #print('cas 1')
        if (s==0) :
            L = K
            FNKLs = FANKK0(N, K, K, 0, k, m, n, rho, ga, E0, R, betatype, path)
        elif (s==1) :
            if (L==K) :
                FNKLs = FVNKK1(N, K, K, 1, k, m, n, rho, gv, E0, R, betatype, path)
            elif (L==K-1) :
                FNKLs = FANKKm11(N, K, K-1, 1, k, m, n, rho, ga, E0, R, betatype, path)
            elif (L==K+1) :
                FNKLs = FANKKp11(N, K, K+1, 1, k, m, n, rho, ga, E0, R, betatype, path)
              
    elif dJ == (-1)**(K):
        #print('cas 2')
        if (s==0) :
            L = K
            FNKLs = FVNKK0(N, K, K, 0, k, m, n, rho, gv, E0, R, betatype, path)
        elif (s==1) :
            if (L==K) :
                FNKLs = FANKK1(N, K, K, 1, k, m, n, rho, ga, E0, R, betatype, path)
            elif (L==K-1) :
                FNKLs = FVNKLs(N, K, K-1, 1, k, m, n, rho, gv, E0, R, cvc, betatype, path) 
            elif (L==K+1) :
                FNKLs = FVNKLs(N, K, K+1, 1, k, m, n, rho, gv, E0, R, cvc, betatype, path) 
    
    #FNKLs = FNKLs if (m>=0) and (n>=0) else 0
    #print(f"F{N}{K}{L}{s}({k},{m},{n},{rho}) : {FNKLs:.6f}") #if (K==0) or (K==1) else None
    
    _FN_cache[key] = FNKLs
    return FNKLs

#################################################
