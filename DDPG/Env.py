
# -*- coding: utf-8 -*-
"""
Created on Sat Nov  5 13:31:08 2022

@author: Maryam
"""
import numpy as np
import random
import math
import time

np.random.seed(1375)

class Environment:
    
    def __init__(self, n_mno, n_uav, n_subchannel):# x_min, x_max, y_min, y_max):
        
        self.n_mno = n_mno
        self.n_uav = n_uav
        self.n_subchannel = n_subchannel
        self.uav_sense = 3  # consensus parameter for sensing
    
    def sense(self):
        
        #ch_sense = np.zeros([self.n_uav, self.n_subchannel])
        ch_sense = np.random.random([self.n_uav, self.n_subchannel])
            
        # _____Because of the randomness _______
        for i in range(self.n_uav):    
            for j in range(self.n_subchannel):
                
                if ch_sense[i, j] >=0.5 :
                    ch_sense[i, j] = 1  # goes for auction
                else:
                    ch_sense[i, j] = 0  # 0 means it is busy            
          
        for j in range(self.n_subchannel):
                # Decision making on whether the block is busy or not
            if np.sum(ch_sense[:, j])>=self.uav_sense:
                ch_sense[:, j] = 1
            else:
                ch_sense[:, j] = 0
                    
        return ch_sense
    
    def mno_requests(self, block_req, bids, value):
        
        mno_req = np.zeros([self.n_mno, 3]) # mno_req[][0] is for blocks 
        # block_req = [3, 8, 2, 9, 1]
        # block_req = np.array(block_req)
        # mno_req[][1] is for bids, mno_req[][2] is for values
        #________ Request for blocks __________
        for i in range(self.n_mno):
            
            mno_req[i, 0] = block_req[i]
        #________ Bid __________
            if mno_req[i, 0] != 0:
                mno_req[i, 1] = bids[i]  # 5 minimum bid
        #________ Values __________
            mno_req[i, 2] = value[i]
            
        return mno_req
    
    def knapsack_alg(self, mno_req, ch_sense, original):
        
        selected_mno = 0
        selected_mno = np.where(mno_req[:, 0]!=0)[0] # number of mnos which have requested blocks
        # values = np.zeros(len(selected_mno))
        # weights = np.zeros(len(selected_mno))
        values = np.zeros(self.n_mno)
        weights = np.zeros(self.n_mno)
        
        # for i in range(len(selected_mno)):
        #     values[i] = mno_req[selected_mno[i], 1] # bids
        #     weights[i] = mno_req[selected_mno[i], 0] # number of requested blocks
        for i in range(self.n_mno):
             values[i] = mno_req[i, 1] # bids
             weights[i] = mno_req[i, 0] # number of requested blocks
        max_weights = sum(ch_sense[:])
                
        rows = int(self.n_mno + 1)
        cols = int(max_weights + 1)
        #_______ numpy to list conversion _____
        values = values.tolist()
        weights = weights.tolist()
        values = [0] + values
        weights = [0] + weights
        
        dp_array = [[0 for i in range(cols)] for j in range(rows)]
        
        # values
        for i in range(1, rows):
            # weights
            for j in range(1, cols):
                # if this weight exceeds max_weight at that point
                if j - weights[i] < 0:
                    dp_array[i][j] = dp_array[i - 1][j]

                # max of -> last ele taken | this ele taken + max of previous values possible
                else:
                    dp_array[i][j] = max(dp_array[i - 1][j], (values[i])+ dp_array[i - 1][j - int(weights[i])])
        
        values_chosen = []
        mno_chosen = []
        i = rows - 1
        j = cols - 1

        # Get the items to be picked
        while i > 0 and j > 0:

            # ith element is added
            if dp_array[i][j] != dp_array[i - 1][j]:
                # add the value
                values_chosen.append((values[i]))
                mno_chosen.append(i)
                # decrease the weight possible (j)
                j = j - int(weights[i])
                # go to previous row
                i = i - 1

            else:
                i = i - 1    
                
        mno_chosen = [x-1 for x in mno_chosen]
        # mm = 1        
        # for i in range(self.n_mno):
        #     mm *= mno_req[i, 0]
        
        # if original:
        #     if mm!=0:  
        #         mno_chosen = [x-1 for x in mno_chosen]
        #     else:
        #         b = np.where(mno_req[:, 0]==0)
        #         for j in range(len(b)):
        #             if (b[j][0]+1) in mno_chosen: #while
        #                 c = np.where(mno_chosen[:]==(b[j][0]+1))
        #                 mno_chosen[c[j][0]] -= 1 
                        
        return dp_array[rows - 1][cols - 1], values_chosen, mno_chosen
    
    def payment(self, mno_req, ch_sense):
        
        table_filled, chosen_bids, winners = self.knapsack_alg(mno_req, ch_sense, original=True)
        #winners = [x-1 for x in winners]
        n_winners = len(winners) 
        payments = np.zeros(self.n_mno)
        payoffs = np.zeros(self.n_mno)
        
        for i in range(n_winners):
            #social value without winner - modified auction
            mno_req_new = mno_req.copy()
            mno_req_new[winners[i], :] = 0
            t_f1, chosen_bids1, winners1 = self.knapsack_alg(mno_req_new, \
                                                             ch_sense, original=False)
                        
            sv_ww = sum(chosen_bids1)
            #social value without bid - original auction
            sv_wb = sum(chosen_bids) - mno_req[winners[i], 1]
            payments[winners[i]] = sv_ww - sv_wb
            ######
            # print("payment:",payments)
            #######
            payoffs[winners[i]] = mno_req[winners[i], 2] - payments[winners[i]] #utility
        
        return payments, payoffs, winners
    
    def reset(self):
        bids_coef = np.array([2, 3, 1, 4, 2, 6, 1, 3, 5, 2])
        values_coef = 5 *np.array([1.2, 2.3, 1.8, 3.0, 1.5, 3.2, 1.7, 4, 1.5, 2.4])
        # bids_coef = np.array([2, 3, 1, 4, 2])
        # values_coef = 5 *np.array([1.2, 2.3, 1.8, 3.0, 1.5]) 
        block_req =  np.zeros(self.n_mno)
        bids = np.zeros(self.n_mno)
        values =  np.zeros(self.n_mno)
        ch_sense = self.sense()
        n_req =  np.zeros(self.n_mno)
        n_win =  np.zeros(self.n_mno)
        
        for i in range(self.n_mno):
                
                x = np.sum(ch_sense[i, :])
                block_req[i] = np.random.randint(x+1)
                values[i] = values_coef[i] * block_req[i]
                bids[i] =  bids_coef[i] * block_req[i] 
                
        mno_request = self.mno_requests(block_req, bids, values)
        payoffs = np.zeros(self.n_mno)
        
        obs = np.concatenate((np.reshape(mno_request, -1), np.reshape(ch_sense[0], -1),\
                              np.reshape(n_req, -1), np.reshape(n_win, -1),\
                              np.reshape(payoffs, -1)), axis = 0)
        
        return obs
    
    def step(self, action, obs_old):
        done = 0 
        bids_coef = np.array([2, 3, 1, 4, 2, 6, 1, 3, 5, 2])
        values_coef = 5 *np.array([1.2, 2.3, 1.8, 3.0, 1.5, 3.2, 1.7, 4, 1.5, 2.4]) 
        bids_ =  np.zeros(self.n_mno)
        values_ =  np.zeros(self.n_mno)
        # Getting current observations
        mno_request = obs_old[0: self.n_mno*3].reshape(self.n_mno, 3)
        ch_sense = obs_old[3*self.n_mno: 3*self.n_mno+self.n_subchannel].reshape(self.n_subchannel, 1)
        n1 = 3*self.n_mno+self.n_subchannel
        n_req = obs_old[n1: n1+self.n_mno].reshape(self.n_mno, 1)
        n_win = obs_old[n1+self.n_mno: n1+2*self.n_mno].reshape(self.n_mno, 1)
       
        
        for i in range(self.n_mno):
            if mno_request[i, 0]!=0:
                n_req[i] += 1
               
        payments, payoffs, winners = self.payment(mno_request, ch_sense)
        
        
        for x in winners:
                n_win[x] += 1
                
        block_req_ =  np.zeros(self.n_mno)
        # Apply actions to current observations to get new obs
        for i in range(self.n_mno):
            
                ch_sense_ = self.sense()
                x = np.sum(ch_sense_[i, :])
                block_req_[i] = np.random.randint(x+1)
                values_[i] = values_coef[i] * block_req_[i]
                bids_[i] =  bids_coef[i] * block_req_[i] * ((action[i]+1)/2)    
                
        mno_request_ = self.mno_requests(block_req_, bids_, values_)        
       
        # Fairness calculation
        x_mno = np.zeros(self.n_mno)
        x_mno2 = np.zeros(self.n_mno)
        
        for i in range(self.n_mno):
            if n_req[i]!=0: 
                x_mno[i] = n_win[i]/n_req[i]
                x_mno2[i] = (n_win[i]/n_req[i])**2
            else: 
                #----------
                x_mno[i] = .5
                x_mno2[i] = .5
                
        f = ((np.sum(x_mno[:]))**2)/(self.n_mno*(np.sum(x_mno2[:]))) 
        #fair.append(f)
        reward = f
        # c1=1
        # c2=100
        # reward = ((c1*np.sum(payments[:])) + c2*f)  # fairness as reward
        
        # req_block = 0
        # for x in winners:
        #     req_block += mno_request[x, 0]
        
        # if req_block!=0:
        #     zz = np.sum(payments[:])/req_block
        # else:
        #     zz = 0
        # print("Utility = ", zz)
        
        obs_ = np.concatenate((np.reshape(mno_request_, -1), np.reshape(ch_sense_[0], -1),\
                              np.reshape(n_req, -1), np.reshape(n_win, -1),\
                              np.reshape(payoffs, -1)), axis = 0)          
         
        
        return obs_, reward, payments, done

#%%

# env = Environment(5, 5, 20, 2, 5, 0, 200, 0, 200)
# ch_sense = env.sense()
# mno_request = env.mno_requests(ch_sense)
# payments, payoffs = env.payment(mno_request, ch_sense)
#if sum(mno_request[:, 0])<= self.n_subchannel:
    