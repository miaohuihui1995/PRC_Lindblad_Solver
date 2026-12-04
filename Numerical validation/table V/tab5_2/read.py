# -*- coding:utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt

rho_ev_1 = np.load('rho_ev1.npy')
rho_ev_2 = np.load('rho_ev2.npy')
rho_ev_3 = np.load('rho_ev3.npy')
rho_ev_4 = np.load('rho_ev4.npy')

font = {'size': 13,}

n = 9

E0_1 = np.zeros(len(rho_ev_1))
E1_1 = np.zeros(len(rho_ev_1))
E2_1 = np.zeros(len(rho_ev_1))
for i in range(len(rho_ev_1)):
    for j in range(n):
        if(j == 8):
            E0_1[i] += rho_ev_1[i][j]
        elif(j < 8 and j >= 4):
            E1_1[i] += rho_ev_1[i][j]
        else:
            E2_1[i] += rho_ev_1[i][j]

E0_2 = np.zeros(len(rho_ev_2))
E1_2 = np.zeros(len(rho_ev_2))
E2_2 = np.zeros(len(rho_ev_2))
for i in range(len(rho_ev_2)):
    for j in range(n):
        if(j == 8):
            E0_2[i] += rho_ev_2[i][j]
        elif(j < 8 and j >= 4):
            E1_2[i] += rho_ev_2[i][j]
        else:
            E2_2[i] += rho_ev_2[i][j]

E0_3 = np.zeros(len(rho_ev_3))
E1_3 = np.zeros(len(rho_ev_3))
E2_3 = np.zeros(len(rho_ev_3))
for i in range(len(rho_ev_3)):
    for j in range(n):
        if(j == 8):
            E0_3[i] += rho_ev_3[i][j]
        elif(j < 8 and j >= 4):
            E1_3[i] += rho_ev_3[i][j]
        else:
            E2_3[i] += rho_ev_3[i][j]

E0_4 = np.zeros(len(rho_ev_4))
E1_4 = np.zeros(len(rho_ev_4))
E2_4 = np.zeros(len(rho_ev_4))
for i in range(len(rho_ev_4)):
    for j in range(n):
        if(j == 8):
            E0_4[i] += rho_ev_4[i][j]
        elif(j < 8 and j >= 4):
            E1_4[i] += rho_ev_4[i][j]
        else:
            E2_4[i] += rho_ev_4[i][j]

print(np.max(np.abs(E0_1 - E0_2)))
print(np.max(np.abs(E1_1 - E1_2)))
print(np.max(np.abs(E2_1 - E2_2)))

print(np.max(np.abs(E0_2 - E0_3)))
print(np.max(np.abs(E1_2 - E1_3)))
print(np.max(np.abs(E2_2 - E2_3)))

print(np.max(np.abs(E0_3 - E0_4)))
print(np.max(np.abs(E1_3 - E1_4)))
print(np.max(np.abs(E2_3 - E2_4)))

print(np.abs(E0_1[-1] - E0_2[-1]))
print(np.abs(E1_1[-1] - E1_2[-1]))
print(np.abs(E2_1[-1] - E2_2[-1]))

print(np.abs(E0_2[-1] - E0_3[-1]))
print(np.abs(E1_2[-1] - E1_3[-1]))
print(np.abs(E2_2[-1] - E2_3[-1]))

print(np.abs(E0_3[-1] - E0_4[-1]))
print(np.abs(E1_3[-1] - E1_4[-1]))
print(np.abs(E2_3[-1] - E2_4[-1]))
