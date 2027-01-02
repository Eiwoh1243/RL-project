import torch
import torch.nn as nn
import sys
from collections import deque
print(sys.path[0]) # python -m tests.test_suite
from quoridor_env.quoridor_sim.quoridor_env import QuoridorEnv
from src.agents.reinforce_agent import DummyAgent
from src.agents.reinforce_agent import training, testing, Standard_Replay_Buffer, sanity_check, multi_head_select

agent_0 = DummyAgent(0)
agent_1 = DummyAgent(1)
replay_0 = Standard_Replay_Buffer(0)
replay_1 = Standard_Replay_Buffer(1)
env = QuoridorEnv()

training(agent_0, agent_1, replay_0, replay_1, env, num_episodes=1000, num_iterations=60)
#sanity_check(agent_0, agent_1, replay_0, replay_1, env) # Used to check whether my code was the cause for the agent not learning.
