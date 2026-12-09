#!/usr/bin/env python3
"""Diagnostics for leading form factors in 6He, not a complete order-matched correction."""
from pathlib import Path
from functools import lru_cache
import sys,types,warnings,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
try: import AO
except ImportError: sys.modules['AO']=types.ModuleType('AO')
import Constants as C, Utilities as U, FF
U.GKLs2=lru_cache(None)(U.GKLs)
path=str(ROOT/'OBTD_R1_6He.txt')
A=6; Z=3; R=C.r0*A**(1/3)/C.ERCWL
W0=1+3507.8/C.me # illustrative, endpoint convention under verification
args=(1.,1.27,W0,R,False,'beta-',path,None,'theo')
# fixed indices to avoid incidental cache issues
with warnings.catch_warnings():
 warnings.simplefilter('ignore')
 def F(*indices): return FF.FNKLs(*indices,*args)
 A0=F(0,0,0,0,1,0,0,0)
 C00=-F(0,1,0,1,1,0,0,0)
 F110=F(0,1,1,0,1,0,0,0)
 F111=F(0,1,1,1,1,0,0,0)
 dC=W0*R/3*(-F110/np.sqrt(3)+np.sqrt(2/3)*F111)
 E00=np.sqrt(2/3)*F110+1/np.sqrt(3)*F111
 F00=np.sqrt(2/3)*F110-1/np.sqrt(3)*F111
 C01=C00+dC
 deltaD= -4*np.sqrt(2)/9*W0*R*E00/C00
 deltaD2= -4*np.sqrt(2)/9*W0*R*E00/C01
 print(f'R={R:.10f}; W0={W0:.10f}; W0R={W0*R:.10f}')
 for n,v in [('A0',A0),('C0 leading',C00),('F110',F110),('F111',F111),('deltaC',dC),('deltaC/C0',dC/C00),('E00 leading',E00),('F0 leading',F00),('deltaD E00 / C0',deltaD),('deltaD E00 / (C0+deltaC)',deltaD2),('cross term',deltaD2-deltaD)]:print(f'{n:32s} {v:+.12g}')
