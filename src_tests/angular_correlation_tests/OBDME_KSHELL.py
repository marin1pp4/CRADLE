#################################################
#  OBDME_KSHELL.py file
#  Read the OBDME (OBTD) file from KSHELL code and convert this file to the calculations
#
#  Usage :
#    python3 OBDME_KSHELL.py fileName betatype A Z Ji dJ fd_K nucleus
#    -> python3 OBDME_KSHELL.py fileName beta- 210 83 1.0 -1.0 1 Bi
#
#  Parameters :
#    :param betatype: beta- or beta+ (beta+ = EC also)
#    :param fd_K: forbideness degree (=0 for allowed, =1 for First unique, ...)
#
#################################################
import sys
import os
import numpy as np

def k_identification(n, l, j):
    """
    Identify the value of k (=kappa) using 
    n : main radial quantum number
    l :orbital quantum number
    j : angular momentum of the subshell
    """
    j = j/2
    if l == 0 : # s
        return -1
    elif l == 1 : # p
        if j == 1/2 :
            return 1
        elif j == 3/2 :
            return -2
    elif l == 2 : # d
        if j == 3/2 :
            return 2
        elif j == 5/2 :
            return -3
    elif l == 3 : # f
        if j == 5/2 :
            return 3
        elif j == 7/2 :
            return -4
    elif l == 4 : # g
        if j == 7/2 :
            return 4
        elif j == 9/2 : 
            return -5
    elif l == 5 : # h
        if j == 9/2 :
            return 5
        elif j == 11/2 :
            return -6
    elif l == 6 : # i
        if j == 11/2 :
            return 6
        elif j == 13/2 :
            return -7
    elif l == 7 : # j
        if j == 13/2 :
            return 7
        elif j == 15/2 :
            return -8
           
def find_rank(file):
    """
    Return the Rank value (eq to delta J)
    """
    with open(file, newline='\n') as fichier_txt: 
        f = open(file, 'r')
        for lines in fichier_txt:
            data = lines.split()
            if len(data) == 5 :
                if data[1] == 'rank' :
                    rank = int(data[2])
        f.close()
        return rank

def find_Ji(file):
    with open(file, newline='\n') as fichier_txt: 
        f = open(file, 'r')
        for lines in fichier_txt:
            data = lines.split()
            if (len(data) == 7) :
                raw_Ji = data[2][0] + data[2][1] + data[2][2]
                print(float(raw_Ji))
            
    
        f.close()
    return Ji        
             
def data_transition(file) : 
    """
    Return list (2x5) with the index value and OBTD value from OBTD file of kshell
    """
    data_transition = []
    with open(file, newline='\n') as fichier_txt: 
        f = open(file, 'r')
        for lines in fichier_txt:
            data = lines.split()
            
            if (len(data) == 5) :
                if data[0] != '#' :
                    
                    data_transition.append(data) 
        
        del(data_transition[0])
        del(data_transition[0])
        del(data_transition[0])            
        f.close()
        return data_transition

def data_index(file) :
    """
    Return list (2x5) with the link between the index value and the n, l, 2j values
    """
    data_idx = []
    with open(file, newline='\n') as fichier_txt: 
        f = open(file, 'r')
        for lines in fichier_txt:
            data = lines.split()
            if len(data) == 6 :
                del(data[0])
                data_idx.append(data)
        f.close()
        del(data_idx[0])
    return data_idx
    
def translate(file) :
    """
    Create a file 'OBTD_R'+Rank+'_'+A+nucleus+'.txt' in the form 
    #    betatype    A    Z    Ji    dJ    nucleus_name    #
    Rank    kappa_i    kappa_f    ni    nf    OBTD
    ...    
    """
    data_transi = data_transition(file)
    data_idx = data_index(file)
    R = str(find_rank(file))
    Rank = find_rank(file)
    
    target_folder = "../OBTDs/"
    file_name = 'OBTD_R' + R + '_' + A + nucleus + '.txt'
    file_path = os.path.join(target_folder, file_name)
    
    if not os.path.exists(target_folder): # Check and create the file
        os.makedirs(target_folder)
    
    with open(file_path, 'w') as fichier_txt: 
        fichier_txt.write('#\t'+betatype+'\t'+A+'\t'+Z+'\t'+Ji+'\t'+dJ+'\t'+nucleus+'\t'+'#\n')
        for p in range(len(data_transi)):
            idx_i = data_transi[p][0] # index i = final state
            idx_j = data_transi[p][1] # index j = initial state
            obtd_ij = data_transi[p][2]
            
            for q in range(len(data_idx)) :
                if (idx_i == data_idx[q][0]) :
                    nf, lf, jf = int(data_idx[q][1])+1, int(data_idx[q][2]), int(data_idx[q][3])

                if (idx_j == data_idx[q][0]) :
                    ni, li, ji = int(data_idx[q][1])+1, int(data_idx[q][2]), int(data_idx[q][3])
            
            kappa_i = str(k_identification(ni, li, ji))
            kappa_f = str(k_identification(nf, lf, jf))
            
            print('li : ', li, 'ji : ', ji, 'lf : ', lf, 'jf : ', jf)
            print((-1)**((ji-jf)/2))
            print((1j)**(li+lf+1))
            obtd_ij = float(obtd_ij) * np.sqrt(2*Rank+1) * pow(-1, (li - lf + fd_K)/2)#* (-1)**(ji-jf) * np.real((1j)**(li+lf)) #pow(-1, (li - lf +K)/2) #+ abs(Rank)
            
            fichier_txt.write(R + '\t' + kappa_i + '\t' + kappa_f + '\t' + str(ni) + '\t' + str(nf) + '\t' + str(obtd_ij) + '\n')

fileName = sys.argv[1]
betatype = sys.argv[2]
A = sys.argv[3]
Z = sys.argv[4]
Ji = sys.argv[5]
dJ = sys.argv[6]
fd_K = float(sys.argv[7])
nucleus = str(sys.argv[8])

translate(fileName)
