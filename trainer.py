import os
import random

from tqdm.auto import tqdm

from dataclasses import dataclass, asdict

import gymnasium
from gymnasium.wrappers.vector import RecordVideo
from vizdoom import gymnasium_wrapper
import imageio

import numpy as np
import torch
import torch.optim as optim
from torch.nn import functional as F

from rl_agent import RLConfig, RLAgentMLP, RLAgentConv

SEED=3407

@dataclass
class TrainConfig:
    full_sessions: int = 1024
    start_session: int = 0
    lr: float = 1e-4
    batch_size: int = 8

    disc_rate: float = 0.99
    entr_weight: float = 0.01

    run_name: str = "rlconv_test_multigame_2"
    run_location: str = f"./runs/{run_name}"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def setup_env(config):
    env = gymnasium.make_vec("VizdoomDefendCenter-v1", render_mode="rgb_array", num_envs=config.batch_size, 
                             vectorization_mode='async', frame_skip=4, vector_kwargs=dict(context="spawn"))

    env = RecordVideo(
        env,
        video_folder="./videos",
        episode_trigger=lambda episode_id: False
    )
    return env

def save_state(config, model, optimizer, scheduler, last_session):
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "config": asdict(config),
        "last_session": last_session

    }
    torch.save(checkpoint, os.path.join(config.run_location, "ckpt", f"{last_session}_step.pt"))

def save_video(frames, path, fps=35):
    imageio.mimsave(path, frames, fps=fps)

def load_state(ckpt_dir, config, model, optimizer, scheduler):
    last_ckpt = None
    for ckpt in os.listdir(ckpt_dir):
        if ckpt.endswith('pt'):
            if not last_ckpt:
                last_ckpt = ckpt
                continue
            new_step = ckpt.split('_')[0]
            rec_step = last_ckpt.split('_')[0]
            if int(new_step) > int(rec_step):
                last_ckpt = ckpt
    if last_ckpt:
        state_dict = torch.load(os.path.join(ckpt_dir, last_ckpt), weights_only=False)
        model.load_state_dict(state_dict["model_state"])
        optimizer.load_state_dict(state_dict["optimizer_state"])
        # scheduler.load_state_dict(state_dict["scheduler_state"])

        fs = config.full_sessions

        config = TrainConfig(**state_dict["config"])
        config.start_session = state_dict["last_session"] + 1
        config.full_sessions = fs
    return config

def main():
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rl_config = RLConfig()
    model = RLAgentConv(rl_config).to(device).to(torch.float32)

    train_config = TrainConfig()
    
    ckpt_dir = os.path.join(train_config.run_location, 'ckpt')
    logs_dir = os.path.join(train_config.run_location, 'logs')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    optimizer = optim.Adam(model.parameters(), lr=train_config.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=train_config.full_sessions// 3)

    train_config = load_state(ckpt_dir, train_config, model, optimizer, scheduler)

    print(f"Starting training from step {train_config.start_session}")

    model.train()
    losses = []

    env = setup_env(train_config)
    obs, info = env.reset(seed=SEED)
    for session in tqdm(range(train_config.start_session, train_config.full_sessions), desc="Training rl agent"):
        
        log_probs, entropies, rewards, masks = [], [], [], []
        alive_mask = np.ones(train_config.batch_size, dtype=bool)
        frames = []
        while any(alive_mask):
            if alive_mask[0]:frames.append(obs['screen'][0].copy())

            torch_obs = torch.as_tensor(obs['screen'], dtype=torch.float32).to(device) / 255
            torch_obs = torch_obs.permute(0, 3, 1, 2)

            logits = model(torch_obs)
            distr = torch.distributions.Categorical(logits=logits)
            action = distr.sample()
            log_probs.append(distr.log_prob(action))
            entropies.append(distr.entropy())
            masks.append(alive_mask.copy())

            obs, reward, term, trunc, info = env.step(action.cpu().numpy())
            rewards.append(reward * alive_mask)
            alive_mask = alive_mask & (~(term | trunc))

        returns, rew = np.zeros((len(rewards), train_config.batch_size)), np.zeros(train_config.batch_size)
        for rew_i in range(len(rewards)-1, -1, -1):
            rew = rewards[rew_i] + train_config.disc_rate * rew
            returns[rew_i] = rew

        mask = torch.as_tensor(np.array(masks)).to(device)
        returns = torch.as_tensor(returns).to(device)[mask]
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        pol_rew = (torch.stack(log_probs)[mask] * returns).mean()
        ent_rew = torch.stack(entropies)[mask].mean() * train_config.entr_weight

        loss = -(pol_rew + ent_rew)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        obs, info = env.reset()

        if session % 64 == 0:
            save_state(train_config, model, optimizer, scheduler, session)
        if session == 0:
            path_name = "first_session.mp4"
        else:
            path_name = "last_session.mp4"
        save_video(frames, os.path.join(logs_dir, path_name))
        frames = []

    env.close()
    with open(os.path.join(logs_dir, "losses.txt"), "w") as f:
        results = "\n".join(f"{id} {ses:.6f}" for id, ses in enumerate(losses))
        f.write(results)

if __name__ == "__main__":
    main()