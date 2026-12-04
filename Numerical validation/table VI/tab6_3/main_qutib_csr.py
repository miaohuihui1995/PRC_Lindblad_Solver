##################################################
#             Miao Hui-hui, aspirant             #
# Faculty CMC, Lomonosov Moscow State University #
#                hhmiao@cs.msu.ru                #
##################################################


# -*- coding:utf-8 -*-
import numpy as np
import scipy.linalg as scpl
import time
import copy
import qutip as qt
import matplotlib.pyplot as plt
np.seterr(divide = 'ignore', invalid = 'ignore')

N = 1

total_start = time.time()

time1 = 0.
time2 = 0.
time3 = 0.
time4 = 0.

for ii in range(N):

    ##################################################
    ##########     GENERATION OF STATES     ##########
    ##################################################

    start = time.time()
    
    n_atom = 3 # Number of atoms
    list_states_tmp = []
    cnt1 = -1
    for i1 in range(2):
        cnt1 += 1
        cnt2 = -1
        for i2 in range(2):
            cnt2 += 1
            cnt3 = -1
            for i3 in range(2):
                cnt3 += 1
                cnt4 = -1
                for i4 in range(2):
                    cnt4 += 1
                    cnt5 = -1
                    for i5 in range(2):
                        cnt5 += 1
                        cnt6 = -1
                        for i6 in range(2):
                            cnt6 += 1
                            if((cnt1 + cnt2 <= 1) and (cnt3 + cnt4 <= 1) and (cnt5 + cnt6 <= 1)):
                                list_states_tmp.append([cnt1, cnt2, cnt3, cnt4, cnt5, cnt6])
    list_states = []
    for i in range(n_atom + 1):
        for j in range(len(list_states_tmp)):
            summa = 0
            for k in range(len(list_states_tmp[0])):
                summa += list_states_tmp[j][k]
            if(summa == (n_atom - i)):
                list_states.append(list_states_tmp[j])

    list_inters = []
    for i in range(len(list_states)):
        for j in range(len(list_states)):
            tmp = 0
            check0 = 0
            check1 = 0
            for k in range(int(len(list_states[0]) / 2)):
                if(list_states[i][2 * k] == list_states[j][2 * k] and list_states[i][2 * k + 1] == list_states[j][2 * k + 1]):
                    tmp += 1
                check0 += (list_states[i][2 * k] + list_states[i][2 * k + 1])
                check1 += (list_states[j][2 * k] + list_states[j][2 * k + 1])
            if(tmp == n_atom - 1 and check0 == check1):
                list_inters.append([i, j])

    list_disses = []
    for i in range(len(list_states)):
        for j in range(len(list_states)):
            tmp = 0
            check = 0
            check0 = 0
            check1 = 0
            for k in range(int(len(list_states[0]) / 2)):
                if(list_states[i][2 * k] == list_states[j][2 * k] and list_states[i][2 * k + 1] == list_states[j][2 * k + 1]):
                    tmp += 1
                else:
                    if(list_states[i][2 * k] != list_states[j][2 * k]):
                        check = 1
                check0 += (list_states[i][2 * k] + list_states[i][2 * k + 1])
                check1 += (list_states[j][2 * k] + list_states[j][2 * k + 1])
            if(tmp == n_atom - 1 and check == 1 and check0 != check1 and i < j):
                list_disses.append([i, j])
    #print(list_states)
    print(len(list_states))
    #print(list_inters)
    #print(len(list_inters))
    #print(list_disses)
    print(len(list_disses))
    #exit()
    

    ##################################################
    ##########          PARAMETERS          ##########
    ##################################################

    hbar = 1.
    w = 10 ** 8
    g = 10 ** 6
    gamma = 10 ** 6
    
    ##################################################
    ##########         HAMILITONIAN         ##########
    ##################################################

    # Build the Hamiltonian with the help of above groups

    H_m = np.zeros((len(list_states), len(list_states)))
    for i in range(len(list_inters)):
        H_m[list_inters[i][0]][list_inters[i][1]] = g
    for i in range(len(list_states)):
        cnt = 0
        for j in range(len(list_states[0])):
            cnt += list_states[i][j]
        H_m[i][i] = cnt * hbar * w
    H_m = qt.Qobj(H_m).to('csr')
    #print(H_m)
    #exit()

    end = time.time()
    time1 += end - start
    
    # Build the initial density matrix
    psi0 = qt.basis(len(list_states), 0)

    c_ops = []
    for i in range(len(list_disses)):
        a = np.zeros((len(list_states), len(list_states)))
        a[list_disses[i][1]][list_disses[i][0]] = 1.
        a = qt.Qobj(a)
        c_ops.append((np.sqrt(gamma) * a).to('csr'))

    e_ops = []
    for i in range(len(list_states)):
        e_ops.append((qt.basis(len(list_states), i) * qt.basis(len(list_states), i).dag()).to('csr'))
    
    tlist = np.linspace(0, 2 * 10 ** -5, 2001)
    
    start = time.time()
    result = qt.mesolve(H_m, psi0, tlist, c_ops, e_ops=e_ops)
    end = time.time()
    print("time: %d h %d m %.6f s" % ((((end - start) / N) // 3600), ((((end - start) / N) % 3600) // 60), ((((end - start) / N) % 3600) % 60)))

    x_mesh = np.load('x_mesh.npy')
    rho_ev = np.load('rho_ev4.npy')
    n = 27
    E0 = np.zeros(len(rho_ev))
    E1 = np.zeros(len(rho_ev))
    E2 = np.zeros(len(rho_ev))
    E3 = np.zeros(len(rho_ev))
    for i in range(len(rho_ev)):
        for j in range(n):
            if(j == 26):
                E0[i] += rho_ev[i][j]
            elif(j < 26 and j >= 20):
                E1[i] += rho_ev[i][j]
            elif(j < 20 and j >= 8):
                E2[i] += rho_ev[i][j]
            else:
                E3[i] += rho_ev[i][j]

    sum_curve3 = result.expect[0] + result.expect[1] + result.expect[2] + result.expect[3] + result.expect[4] + result.expect[5] + result.expect[6] + result.expect[7]
    sum_curve2 = result.expect[8] + result.expect[9] + result.expect[10] + result.expect[11] + result.expect[12] + result.expect[13] + result.expect[14] + result.expect[15] + result.expect[16] + result.expect[17] + result.expect[18] + result.expect[19]
    sum_curve1 = result.expect[20] + result.expect[21] + result.expect[22] + result.expect[23] + result.expect[24] + result.expect[25]
    print(np.max(np.abs(result.expect[26] - E0)))
    print(np.max(np.abs(sum_curve1 - E1)))
    print(np.max(np.abs(sum_curve2 - E2)))
    print(np.max(np.abs(sum_curve3 - E3)))

    print(np.abs(result.expect[26][-1] - E0[-1]))
    print(np.abs(sum_curve1[-1] - E1[-1]))
    print(np.abs(sum_curve2[-1] - E2[-1]))
    print(np.abs(sum_curve3[-1] - E3[-1]))
