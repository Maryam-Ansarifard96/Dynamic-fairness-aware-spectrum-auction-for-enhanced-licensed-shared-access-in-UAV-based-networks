
"""
Created on Sat Nov  5 13:31:09 2022

@author: Maryam 
"""
import numpy as np
import random
import math
import matplotlib.pyplot as plt
import time
from Env import Environment


np.random.seed(1375)
import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

#____ parameters ____
n_runs = 1000
n_mno = 5
n_uav = 5
n_subchannel = 20
n_wins = [0 for i in range(n_mno)]
n_req = [0 for i in range(n_mno)]
E = np.ones(n_mno)
Ex = np.zeros(n_mno)
Ey = np.zeros(n_mno) 
all_run_winners = []
env = Environment(n_mno, n_uav, n_subchannel)

#%% Without Learning  
##bids_coef =  np.array([2, 3, 1, 4, 2])#np.random.random(n_mno)
bids_coef = np.array([2, 3, 1, 4, 2, 6, 1, 3, 5, 2])
##values_coef = 5 *np.array([1.2, 2.3, 1.8, 3.0, 1.5])#5 * np.random.random(n_mno)
values_coef = 5 *np.array([1.2, 2.3, 1.8, 3.0, 1.5, 3.2, 1.7, 4, 1.5, 2.4])
block_req = np.zeros(n_mno)   
bids =  np.zeros(n_mno)
values = np.zeros(n_mno)
total_payoffs = np.ones(n_mno) * 0.001
q = np.zeros(n_mno)

# for j in range(n_mno):
#     while values[j]<bids[j]:
#         values[j] = 10 * np.random.random()
fair = []   

for run in range(n_runs):
    
    ch_sense = env.sense()
    ##without weight we should comment "if"
    if run==0:
        for i in range(n_mno):
            
            x = np.sum(ch_sense[i, :])
            block_req[i] = np.random.randint(x+1)
            values[i] = values_coef[i] * block_req[i]
            bids[i] =  bids_coef[i] * block_req[i]           
            
    mno_request = env.mno_requests(block_req, bids, values)
    
    for i in range(n_mno):
        if mno_request[i, 0]!=0:
            n_req[i] += 1
           
    payments, payoffs, winners = env.payment(mno_request, ch_sense)
    for x in winners:
        n_wins[x] += 1
    total_payoffs = np.add(total_payoffs, payoffs)

 #%%   ## with weight
    for i in range(n_mno):
        x = np.sum(ch_sense[i, :])
        block_req[i] = np.random.randint(x+1)
        values[i] = values_coef[i] * block_req[i]
        if run%5!=0 or run==0:
            bids[i] =  bids_coef[i] * block_req[i] * E[i]    
        else:
            #E[i] = 1 - (total_payoffs[i] / (np.sum(total_payoffs)))
            #E[i] =  1 - ((1+n_wins[i])/(1+n_req[i]))
            Ex[i] = 1 - (total_payoffs[i] / (np.sum(total_payoffs)))
            Ey[i] =  1 - ((1+n_wins[i])/(1+n_req[i]))
            E[i] = Ex[i]*Ey[i]
            #E[i] = 1 - q[i]
            bids[i] =  bids_coef[i] * block_req[i] * E[i]        
    

    # Fairness calculation
    x_mno = np.zeros(n_mno)
    x_mno2 = np.zeros(n_mno)
    for i in range(n_mno):
        if n_req[i]!=0: 
            x_mno[i] = n_wins[i]/n_req[i]
            x_mno2[i] = (n_wins[i]/n_req[i])**2
        else: 
            x_mno[i] = 0
            x_mno2[i] = 0
            
    f = ((np.sum(x_mno[:]))**2)/(n_mno*(np.sum(x_mno2[:]))) 
    fair.append(f)
    # Manual Coefficients
    
    # if run%100==0 and run!=0:
    #     if i in winners:
    #         E[i] = 0
    #     else:
        
    #         for i in range(n_mno):
    #         #if i != 
    #         #E[i] =  1 - ((1+n_wins[i])/(1+n_req[i]))
    #         #E[i] =  1 - (n_wins[i]/n_req[i])
    #             E[i] = 1 - (total_payoffs[i] / (np.sum(total_payoffs)))    
            # Ex[i] =  1 - (n_wins[i]/n_req[i])
            # Ey[i] = 1 - (total_payoffs[i] / (np.sum(total_payoffs)))
            # E[i] = Ex[i]*Ey[i]
            
            #E[i] = 1 - q[i]
            #bids[i] = E[i] * bids[i]
           
        # n_wins = [0 for i in range(n_mno)]
        # n_req = [0 for i in range(n_mno)]
        
        
        # best_winner = winners[0]
        # best_bid = bids[winners[0]]
        
        # for i in range(n_mno):
        #     # best_winner = winners[0]
        #     if run != 0 and sum(winners)>0:
        #         if i != winners[0] and bids[i] != 0 and block_req[i] != 0:
        #             q[i] = (bids[winners[0]]/block_req[winners[0]]) / (bids[i]/block_req[i])   
        #         else:
        #             q[i] = 1
        
    all_run_winners.append(winners)
    
    print('run:', run)
    print('fair:', fair[run])
    print('------------')
# plt.plot(fair)    
# plt.ylim([0, 1])
# plt.show()    
