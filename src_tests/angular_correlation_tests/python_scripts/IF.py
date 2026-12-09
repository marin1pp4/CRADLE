#################################################
# IF.py file (I Function)
# I(k, m, n, rho ; r) function for Uniform charge distribution (Ur((r, Z, R)))
# In according with the Nuclear Beta Decay, 1971, H.Behrens and W.Bühring paper
#################################################
import numpy as np
from scipy import integrate
import matplotlib.pyplot as plt

import Utilities

#################################################
# I(k, m, n, rho ; r) Functions
"""
:param k: angular momentum
:param m: total power factor of (meR), (WR), (alphaZ)
:param n: total power factor of (WR), (alphaZ)
:param rho: total power factor of (alphaZ)
:param R: nuclear radius
:param Z: number of proton

"""
#################################################
def I111(k: int, r, R: float):
    i111 = np.where( 
           r <= R, 
           (3/2) - (2*k+1)/(2*(2*k+3)) * np.power(r/R, 2), 
           (2*k+1)/(2*k) * (R/r) - (3/(2*k*(2*k+3))) * np.power(R/r, 2*k+1)
           )    
    return i111


def I222(k: int, r, R: float):
    i222 = np.where(
           r <= R, 
           (9/4) - (3*(k+1))/(2*(2*k+3)) * np.power(r/R, 2) + (2*k+1)/(12*(2*k+3))* np.power(r/R, 4),
           (2*k+1)/(k) * np.power(R/r, 2)*np.log(r/R) + ( 19/12 + 7/(12*(2*k+3)) - 3/(2*np.power(k, 2)*(2*k+3)) )*np.power(R/r, 2) + 3/(2*np.power(k, 2)*(2*k+3)) * np.power(R/r, 2*k+2)
           )  
    return i222


def I221(k: int, r, R: float):
    i221 = np.where(
           r <= R,
           (3/2) - (k+1)/(2*(2*k+3)) * np.power(r/R, 2),
           (4*k+1)/(2*k) * (R/r) - (3*k)/(2*(2*k-1))*np.power(R/r, 2) + 3/(2*k*(2*k+3)*(2*k-1)) * np.power(R/r, 2*k+1)
           )
    return i221


def I211(k: int, r, R: float):
    i211 = np.where(
           r <= R, 
           - 1/(2*(2*k+3)) * np.power(r/R, 2),
           - (1/k) * (R/r) + 3/(2*(2*k-1))*np.power(R/r, 2) - 3/(k*(2*k+3)*(2*k-1)) * np.power(R/r, 2*k+1)
           )
    return i211


def I333(k: int, r, R: float):
    i333 = np.where(
           r <= R,
           27/8 - (9*(4*k+5))/(8*(2*k+5))* np.power(r/R, 2) + (8*k+7)/(8*(2*k+7))* np.power(r/R, 4) - (2*k+1)/(24*(2*k+9))* np.power(r/R, 6),
           (2*k+1)*(2*k+3)/(2*np.power(k, 2)) * np.power(R/r, 3)*np.log(r/R) + (19/12 + 5/(3*k) - 2/np.power(k, 2) - 3/(2*np.power(k, 3)))*np.power(R/r, 3) + 3/(2*np.power(k, 2))*np.power(R/r, 2*k+3)*np.log(r/R) + (45/(8*(2*k+5)) - 21/(8*(2*k+7)) + 1/(3*(2*k+9)) - 5/(3*k) + 2/np.power(k, 2) + 3/(2*np.power(k, 2)))*np.power(R/r, 2*k+3)
           )
    return i333


def I332(k: int, r, R: float):
    i332 = np.where(
           r <= R,
           9/4 - (4*k+5)/(2*(2*k+5))* np.power(r/R, 2) + (8*k+7)/(36*(2*k+7))* np.power(r/R, 4),
           (2*k+3)/(3*k)* np.power(R/r, 2)*np.log(r/R) + (67/36 + 23/(12*(2*k+1)) + 1/k - 1/(2*np.power(k, 2)))* np.power(R/r, 2) - (2*k+3)/(2*(2*k-1))* np.power(R/r, 3) + (4*k-1)/(2*np.power(k, 2)*(2*k-1))* np.power(R/r, 2*k+2) + (-23/(12*(2*k+1)) + 5/(2*(2*k+5)) - 7/(12*(2*k+7)))* np.power(R/r, 2*k+3)
           )
    return i332


def I322(k: int, r, R: float):
    i322 = np.where(
           r <= R,
           9/4 - (3*(2*k+3))/(4*(2*k+5))*np.power(r/R, 2) + (k+2)/(6*(2*k+7))*pow(r/R, 4),
           (2*k+3)/(k)* np.power(R/r, 2)*np.log(r/R) + (19/12 + 69/(12*(2*k+1)) - 3/k - 3/(2*np.power(k, 2)))* np.power(R/r, 2) + (3*(2*k+3))/(4*k*(2*k-1))* np.power(R/r, 3) - 3/(2*np.power(k, 2)*(2*k-1))* np.power(R/r, 2*k+2) + (3/(2*(2*k+5)) - 1/(4*(2*k+7)) - 23/(4*(2*k+1)) + 9/(4*k))* np.power(R/r, 2*k+3)
           )
    return i322


def I331(k: int, r, R: float):
    i331 = np.where(
           r <= R,
           3/2 - (4*k+5)/(6*(2*k+5)) * np.power(r/R, 2),
           (5*k+1)*(2*k+3)/(6*k*(k+1))* (R/r) - (k*(2*k+3))/((2*k-1)*(2*k+1))* np.power(R/r, 2) + 1/(2*k*(2*k-1))* np.power(R/r, 2*k+1) + (7/6 + 5/(6*(2*k+5)) - (5*k+1)*(2*k+3)/(6*k*(k+1)) + (k*(2*k+3))/((2*k-1)*(2*k+1)) - 1/(2*k*(2*k-1)))* np.power(R/r, 2*k+3)
           )
    return i331


def fct1(x, R: float):
    return x * Utilities.Ur(x, R)

def fct2(x, k: int, R: float):
    return np.power(x, 2 * k + 2) * Utilities.Ur(x, R)

def fct3(x, k:int, R: float):
    return np.power(x, 2 * k) * Utilities.Ur(x, R)

def I311(k: int, r, R: float):
    resultat1, resultat2, resultat3 = [], [], []
    for ri in r :
        resultat1.append(integrate.quad(fct1, 0, ri, args=(R))[0])
        resultat2.append(integrate.quad(fct2, 0, ri, args=(k, R))[0])
        resultat3.append(integrate.quad(fct3, 0, ri, args=(k, R))[0])
        
    i311 = ( (4*(k+1)*(2*k+3))/(2*k+1) * np.power(r, -2*k-3) * resultat2 - ((k+1)*(2*k+3))/(2*k+1) * np.power(r, -2*k-1) * resultat3 + (4*(2*k+3))/((2*k+1)*(2*k-1)) * np.power(r, -2) * resultat1 )
    return i311


def I321(k: int, r, R: float):
    resultat1, resultat2 = [], []
    for ri in r :
        resultat1.append(integrate.quad(fct1, 0, ri, args=(R))[0])
        resultat2.append(integrate.quad(fct2, 0, ri, args=(k, R))[0])
    i321 = ((2*(2*k+3))/(2*k+1) * np.power(r, -2) * resultat1 - (2*(2*k+3))/(2*k+1) * np.power(r, -2*k-3) * resultat2)
    return i321  


def I(k: int, r, m: int, n: int, rho: int, Z: int, R: float):
    if rho==0 :
        if not isinstance(r, float):
            I = np.ones(len(r))
        else :
            I = 1
    elif (m==1) and (n==1) and (rho==1):
        I = I111(k, r, R)
    elif (m==2) and (n==1) and (rho==1):
        I = I211(k, r, R)
    elif (m==2) and (n==2) and (rho==1):
        I = I221(k, r, R)
    elif (m==2) and (n==2) and (rho==2):
        I = I222(k, r, R)
    elif (m==3) and (n==3) and (rho==1):
        I = I331(k, r, R)
    
    elif (m==3) and (n==2) and (rho==2):
        I = I322(k, r, R)
    elif (m==3) and (n==3) and (rho==2):
        I = I332(k, r, R)
    elif (m==3) and (n==3) and (rho==3):
        I = I333(k, r, R)
    elif (m==3) and (n==1) and (rho==1):
        I = I311(k, r, R)
    elif (m==3) and (n==2) and (rho==1):
        I = I321(k, r, R)
    else :
        I = np.zeros(len(r))
    return I
#################################################
