# -*- coding: utf-8 -*-
"""
Created on Mon Mar 13 17:15:17 2023

@author: Maryam
"""

import numpy as np
import os
import random
import math
import matplotlib.pyplot as plt
import time
from Env import Environment
from sac_torch import Agent
np.random.seed(1375)

os.environ['KMP_DUPLICATE_LIB_OK']='True'

#____ parameters ____
n_runs = 1
n_mno = 5
n_uav = 5
n_subchannel = 20 
n_wins = [0 for i in range(n_mno)]
n_req = [0 for i in range(n_mno)]
E = np.ones(n_mno)
Ex = np.zeros(n_mno)
Ey = np.zeros(n_mno) 
all_run_winners = []
reward_scale = 2
env = Environment(n_mno, n_uav, n_subchannel)

#%% Learning parameter
alpha = 0.0000001
beta = 0.0000001
gamma = 0.9
env_id = 'Auction Coefficient Learning'
tau = 0.01
max_size = 1000000 
fc1_dims = 400
fc2_dims = 300
batch_size = 32
n_input = 6 * n_mno + n_subchannel
n_actions = n_mno
#%% SAC 
agent = Agent(alpha=0.0003, beta=0.0003, reward_scale=2, 
            input_dims=n_input, tau=0.005,
            env_id=env_id, gamma=0.99, 
            max_size=1000000, layer1_size=256, layer2_size=256,
            batch_size=256, n_actions=n_actions)

#agent = Agent(alpha, beta, n_input, tau, env_id, gamma, n_actions,
#              max_size, fc1_dims, fc2_dims, batch_size, reward_scale)

score_history = [] 
r = []
u = []
win_req0 = []
win_req1 = []
win_req2 = []
win_req3 = []
win_req4 = []
MNO_REQ_MEM = []
CHANNEL_MEM = []
bb=1
decay=.9999
best_score = 0
# for run in range(n_runs):
#     obs = env.reset()
#     done = False
#     score = 0
filename = env_id + '_'+ str(n_runs) + 'games_scale' + str(agent.scale) + \
                '_clamp_on_sigma.png'
figure_file = 'plots/' + filename
load_checkpoint = True
# if load_checkpoint:
#     agent.load_models()
#     env.render(mode='human')
steps = 0
r = []
for i in range(n_runs):
    observation = env.reset()
    done = False
    score = 0
    #while not done:
    for st in range(2000):    
        action = agent.choose_action(observation)
        observation_, reward, pay, done = env.step(action, observation)
        steps += 1
        agent.remember(observation, action, reward, observation_, done)
        #if not load_checkpoint:
        agent.learn()
        score += reward
        observation = observation_
        r.append(reward)
        
         
        
    score_history.append(score)
    avg_score = np.mean(score_history[-100:])

    if avg_score > best_score:
        best_score = avg_score
        if not load_checkpoint:
            agent.save_models()

    print('episode ', i, 'score %.1f' % score,
            'trailing 100 games avg %.1f' % avg_score, 
            'steps %d' % steps, env_id, 
            ' scale ', agent.scale)

    # #agent.noise.reset()
    
    # #while not done:
    # for step in range(2000):
    #     #------------------
    #     bb = bb*decay
    #     # obs=obs/(1+max(obs))
    #     #------------------
    #     action = agent.choose_action(obs)
    #     action_= action+np.random.randn(1,5)
    #     action_= np.clip(action_,-1,1)
    #     action_= np.reshape(action_, n_mno)
    #     obs_, reward, payments, done = env.step(action_, obs)
    #     #------------------
    #     # obs_=obs_/(1+max(obs_))
    #     #------------------
    #     agent.remember(obs, action, reward, obs_, done)
    #     agent.learn()
    #     score += reward
    #     # print('run:', run)
    #     print('step:', step)
    #     # print(reward)
    #     # print('-----')
        
        
    #     # Win to request ratio per MNO______
    #     number_req = obs[n_subchannel+3*n_mno:n_subchannel+4*n_mno].reshape(n_mno)
    #     number_win = obs[n_subchannel+4*n_mno:n_subchannel+5*n_mno].reshape(n_mno)
    #     win_req0.append(number_win[0]/number_req[0])
    #     win_req00 = np.array(win_req0)
    #     win_req1.append(number_win[1]/number_req[1])
    #     win_req11 = np.array(win_req1)
    #     win_req2.append(number_win[2]/number_req[2])
    #     win_req22 = np.array(win_req2)
    #     win_req3.append(number_win[3]/number_req[3])
    #     win_req33 = np.array(win_req3)
    #     win_req4.append(number_win[4]/number_req[4])
    #     win_req44 = np.array(win_req4)
    #     #_____mno request memory______________
    #     MNO_REQ_MEM.append(obs[0:3*n_mno].reshape(n_mno, 3))
    #     #__  Channel sense memory________
    #     CHANNEL_MEM.append(obs[3*n_mno:3*n_mno+n_subchannel].reshape(n_subchannel))
        
    #     obs = obs_
    #     u.append(np.sum(payments[:]))
    #     r.append(reward)
        
#%% Without Learning  
# bids_coef =  np.array([2, 3, 1, 4, 2])#np.random.random(n_mno)
# values_coef = 5 *np.array([1.2, 2.3, 1.8, 3.0, 1.5])#5 * np.random.random(n_mno)
# block_req = np.zeros(n_mno)   
# bids =  np.zeros(n_mno)
# values = np.zeros(n_mno)
# total_payoffs = np.zeros(n_mno)
# q = np.zeros(n_mno)

# # for j in range(n_mno):
# #     while values[j]<bids[j]:
# #         values[j] = 10 * np.random.random()
# fair = []   


# for run in range(n_runs):
    
#     ch_sense = env.sense()

# # without weight    
#     for i in range(n_mno):
        
#         x = np.sum(ch_sense[i, :])
#         block_req[i] = np.random.randint(x+1)
#         values[i] = values_coef[i] * block_req[i]
#         bids[i] =  bids_coef[i] * block_req[i]    

            
# # with weight
#     # for i in range(n_mno):
#     #     x = np.sum(ch_sense[i, :])
#     #     block_req[i] = np.random.randint(x+1)
#     #     values[i] = values_coef[i] * block_req[i]
#     #     if run%100!=0 or run==0:
#     #         bids[i] =  bids_coef[i] * block_req[i] * E[i]    
#     #     else:
#     #         #E[i] = 1 - (total_payoffs[i] / (np.sum(total_payoffs)))
#     #         #E[i] =  1 - ((1+n_wins[i])/(1+n_req[i]))
#     #         Ex[i] = 1 - (total_payoffs[i] / (np.sum(total_payoffs)))
#     #         Ey[i] =  1 - ((1+n_wins[i])/(1+n_req[i]))
#     #         E[i] = Ex[i]*Ey[i]
#     #         #E[i] = 1 - q[i]
#     #         bids[i] =  bids_coef[i] * block_req[i] * E[i]
         
        
#     mno_request = env.mno_requests(block_req, bids, values)
    
#     for i in range(n_mno):
#         if mno_request[i, 0]!=0:
#             n_req[i] += 1
           
#     payments, payoffs, winners = env.payment(mno_request, mno_request, ch_sense)
    
#     total_payoffs = np.add(total_payoffs, payoffs)
#     best_winner = winners[0]
#     best_bid = bids[winners[0]]
    
#     # for i in range(n_mno):
#     #     # best_winner = winners[0]
#     #     if run != 0 and sum(winners)>0:
#     #         if i != winners[0] and bids[i] != 0 and block_req[i] != 0:
#     #             q[i] = (bids[winners[0]]/block_req[winners[0]]) / (bids[i]/block_req[i])   
#     #         else:
#     #             q[i] = 1
            
    
#     for x in winners:
#         n_wins[x] += 1
        
        
#     # Fairness calculation
#     x_mno = np.zeros(n_mno)
#     x_mno2 = np.zeros(n_mno)
#     for i in range(n_mno):
#         if n_req[i]!=0: 
#             x_mno[i] = n_wins[i]/n_req[i]
#             x_mno2[i] = (n_wins[i]/n_req[i])**2
#         else: 
#             x_mno[i] = 0
#             x_mno2[i] = 0
            
#     f = ((np.sum(x_mno[:]))**2)/(n_mno*(np.sum(x_mno2[:]))) 
#     fair.append(f)
#     # Manual Coefficient
    
#     # if run%100==0 and run!=0:
#     #     if i in winners:
#     #         E[i] = 0
#     #     else:
        
#     #         for i in range(n_mno):
#     #         #if i != 
#     #         #E[i] =  1 - ((1+n_wins[i])/(1+n_req[i]))
#     #         #E[i] =  1 - (n_wins[i]/n_req[i])
#     #             E[i] = 1 - (total_payoffs[i] / (np.sum(total_payoffs)))    
#             # Ex[i] =  1 - (n_wins[i]/n_req[i])
#             # Ey[i] = 1 - (total_payoffs[i] / (np.sum(total_payoffs)))
#             # E[i] = Ex[i]*Ey[i]
            
#             #E[i] = 1 - q[i]
#             #bids[i] = E[i] * bids[i]
           
#         # n_wins = [0 for i in range(n_mno)]
#         # n_req = [0 for i in range(n_mno)]
        
#     all_run_winners.append(winners)
    
#     print('run:', run)
#     print('fair:', fair[run])
#     print('------------')
#plt.plot(fair)    
#plt.ylim([0, 1])
#plt.show()    
