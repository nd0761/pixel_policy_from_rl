import os
import random

from tqdm.auto import tqdm

from dataclasses import dataclass, asdict

import gymnasium
from gymnasium.wrappers import RecordVideo
from vizdoom import gymnasium_wrapper
import imageio

import numpy as np
import torch
import torch.optim as optim
from torch.nn import functional as F

from rl_agent import RLConfig, RLAgentMLP, RLAgentConv

@dataclass
class TrainConfig:
    steps: int = int(1e6)
    start_step: int = 0
    lr: float = 1e-4
    batch_size: int = 128

    disc_rate: float = 0.99
    entr_weight: float = 0.01

    run_name: str = "rlconv"
    run_location: str = f"./runs/{run_name}"


def set_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def setup_env():
    env = gymnasium.make("VizdoomDefendCenter-v1", render_mode="rgb_array")

    env = RecordVideo(
        env,
        video_folder="./videos",
        episode_trigger=lambda episode_id: False
    )
    return env

def save_state(config, model, optimizer, scheduler, last_step):
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "config": asdict(config),
        "last_step": last_step

    }
    torch.save(checkpoint, os.path.join(config.run_location, "ckpt", f"{last_step}_step.pt"))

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

        config = TrainConfig(**state_dict["config"])
        config.start_step = state_dict["last_step"] + 1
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
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=train_config.steps // 3)

    train_config = load_state(ckpt_dir, train_config, model, optimizer, scheduler)

    print(f"Starting training from step {train_config.start_step}")

    model.train()
    losses = []

    env = setup_env()
    obs, info = env.reset()
    log_probs, entropies, rewards = [], [], []
    frames = []
    for step in tqdm(range(train_config.start_step, train_config.steps), desc="Training rl agent"):
        frames.append(obs['screen'].copy())
        torch_obs = torch.as_tensor(obs['screen'], dtype=torch.float32).to(device) / 255
        torch_obs = torch_obs[None, :].permute(0, 3, 1, 2)

        logits = model(torch_obs)
        distr = torch.distributions.Categorical(logits=logits)
        action = distr.sample()
        log_probs.append(distr.log_prob(action))
        entropies.append(distr.entropy())

        obs, reward, terminated, truncated, info = env.step(action.item())
        rewards.append(reward)

        if terminated or truncated or step == train_config.steps-1:
            returns, rew = [], 0.0
            for new_rew in reversed(rewards):
                rew = new_rew + train_config.disc_rate * rew
                returns.append(rew)
            returns = torch.tensor(list(reversed(returns))).to(device)

            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
            pol_rew = (torch.cat(log_probs) * returns).mean()
            ent_rew = torch.cat(entropies).mean() * train_config.entr_weight

            loss = -(pol_rew + ent_rew)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            losses.append(loss.item())
            log_probs, entropies, rewards = [], [], []
            obs, info = env.reset()

            save_state(train_config, model, optimizer, scheduler, step)
            if train_config.start_step == 0 and len(losses) == 1:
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