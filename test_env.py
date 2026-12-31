import os 

import gymnasium
from gymnasium.wrappers import RecordVideo
from vizdoom import gymnasium_wrapper

import torch
import numpy as np

from rl_agent import RLConfig, RLAgentMLP


env = gymnasium.make("VizdoomDefendCenter-v1", render_mode="rgb_array")

env = RecordVideo(
    env,
    video_folder="./videos",
    episode_trigger=lambda episode_id: False
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = RLConfig()
model = RLAgentMLP(config).to(device).to(torch.float16)


avg_reward = []
obs, info = env.reset()
for _ in range(20000):
   torch_obs = torch.as_tensor(obs['screen'], dtype=torch.float16).to(device)
   torch_obs = torch_obs[None, :]
   torch_obs = torch_obs.permute(0, 3, 1, 2)

   act_logits = model(torch_obs)
   act_probs = torch.softmax(act_logits, dim=1)
   rl_action = act_logits.argmax(dim=1).item()

   obs, reward, terminated, truncated, info = env.step(rl_action)

   if terminated or truncated:
      obs, info = env.reset()
      avg_reward.append(reward)

avg_reward.append(reward)
env.close()

print(f"Average reward per session for an untrained RL agent (): {sum(avg_reward) / len(avg_reward)}")