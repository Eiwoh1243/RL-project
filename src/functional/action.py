import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import numpy as np
from quoridor_sim.quoridor_env import QuoridorEnv
import agent
from visual import draw_board
from visual2 import QuoridorVisualizer
import copy
import random
from collections import deque
from pathlib import Path
import json
import pickle
import time
import matplotlib.pyplot as plt
from new_env_board import NewBoard

def action_sel(agent_model,state,epsilon) -> None: # change None to actual type
    legal = state.game.legal_moves()
    
    if np.random.rand() < epsilon:
        # Random action
        action = random.choice(legal)
        return action

    state = encode_state(state) # change encode func to actual one
    with torch.no_grad():
        q_values = agent_model(state)
    move_indices = [encode_action(a) for a in legal]

    leagal_q_values = q_values[0][move_indices]
    #index 
    best_action_index = torch.argmax(leagal_q_values).item()
    #action
    best_action = legal[best_action_index]
    # if want return index action put return best_action_index
    return best_action

def action_execute(env,action,replay) -> None: # replay 
    state = env.game.get_state()
    legal = state.game.legal_moves()
    env.game.step(action)
    new_state = env.game.get_state()

    replay.push((state, action, new_state))# change to what the replay need 


# test 
# ac = torch.load('ac_0.pth',weights_only=False)
# env = QuoridorEnv()
# action = action_sel(ac, env, epsilon=0.0)
# env.game.step(action) 