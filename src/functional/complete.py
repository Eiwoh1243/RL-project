from quoridor_env.quoridor_sim.quoridor_env import QuoridorEnv
from visual import draw_board
from agent.functional.classes import Standard_Replay_Buffer, Prioritized_Replay_Buffer

# from agent.functional.<insert_agent_file_name> import <insert_agent_class_name>
# from agent.functional.<insert_agent_file_name> import train_step as <agent_specific_train_step_name>

env = QuoridorEnv()
env.reset()

RainbowAgent = None
ReinfroceAgent = None
DDPGAgent = None

# ... To be completed