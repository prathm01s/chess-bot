import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import gymnasium as gym
import numpy as np
import json
import datetime

import rware
from rware.warehouse import Direction
from warehouse_wrapper import WarehouseAnalyticsWrapper
from mappo_models import MAPPO_Actor, MAPPO_Critic

def get_action_masks(env):
    """
    Computes action masks to prevent invalid or collision-bound actions.
    0 means masked out (invalid), 1 means allowed.
    Returns: list of arrays of shape (action_dim,) for each agent.
    """
    masks = []
    # NOTE: grid_size returns (columns, rows) not (rows, columns)
    grid_size = env.unwrapped.grid_size
    
    for idx, agent in enumerate(env.agents):
        # 0: NOOP, 1: FORWARD, 2: LEFT, 3: RIGHT, 4: TOGGLE_LOAD
        mask = np.ones(5, dtype=np.float32)
        
        curr_pos = (agent.x, agent.y)
        is_carrying = getattr(agent, 'carrying_shelf', False)
        
        # Subsumption Architecture: Force Interaction when perfectly positioned
        force_interaction = False
        if not is_carrying:
            requested_shelves = [(s.x, s.y) for s in getattr(env.unwrapped, 'request_queue', getattr(env.unwrapped, 'shelfs', []))]
            if curr_pos in requested_shelves:
                force_interaction = True
        else:
            if curr_pos in env.unwrapped.goals:
                force_interaction = True
                
        if force_interaction:
            mask = np.zeros(5, dtype=np.float32)
            mask[4] = 1.0
            masks.append(mask)
            continue
            
        # Extrapolate target location for a potential FORWARD move
        tx, ty = agent.x, agent.y
        if agent.dir == Direction.UP:
            ty -= 1
        elif agent.dir == Direction.DOWN:
            ty += 1
        elif agent.dir == Direction.LEFT:
            tx -= 1
        elif agent.dir == Direction.RIGHT:
            tx += 1
            
        # Check boundary violation
        is_goal = (tx, ty) in getattr(env.unwrapped, 'goals', [])
        if not is_goal and (tx < 0 or tx >= grid_size[0] or ty < 0 or ty >= grid_size[1]):
            mask[1] = 0.0
            
        # Check static collision with another agent
        for other_agent in env.agents:
            if other_agent != agent:
                if other_agent.x == tx and other_agent.y == ty:
                    mask[1] = 0.0
                    
        masks.append(mask)
    return masks

def get_augmented_obs(obs, num_agents):
    """Appends one-hot agent IDs to decentralized observations"""
    aug_obs = []
    for i in range(num_agents):
        one_hot = np.zeros(num_agents)
        one_hot[i] = 1.0
        aug_obs.append(np.concatenate([obs[i], one_hot]))
    return np.array(aug_obs)

def compute_gae(rewards, values, next_values, dones, gamma, lam):
    advantages = []
    gae = 0
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * next_values[step] * (1 - dones[step]) - values[step]
        gae = delta + gamma * lam * (1 - dones[step]) * gae
        advantages.insert(0, gae)
    return advantages

def train_config(env_id, config_dict, timestamp):
    iterations = config_dict.get("training_iterations", 10000)
    num_steps = config_dict.get("num_steps", 128)
    actor_lr = config_dict.get("actor_lr", 3e-4)
    critic_lr = config_dict.get("critic_lr", 1e-3)
    gamma = config_dict.get("gamma", 0.99)
    lam = config_dict.get("lam", 0.95)
    clip_ratio = config_dict.get("clip_ratio", 0.2)
    entropy_coef = config_dict.get("entropy_coef", 0.01)
    ppo_epochs = config_dict.get("ppo_epochs", 4)
    max_grad_norm = config_dict.get("max_grad_norm", 0.5)
    
    print(f"\n{'='*60}")
    print(f"Initializing MAPPO Training for Configuration: {env_id}")
    print(f"{'='*60}")
    
    # Setup directory structure for this config
    base_dir = f"saved_sessions/{env_id}_{timestamp}"
    log_dir = os.path.join(base_dir, "tensorboard_logs")
    os.makedirs(log_dir, exist_ok=True)
    
    # Save a backup of the configuration used for this session
    with open(os.path.join(base_dir, "training_config.json"), "w") as f:
        json.dump(config_dict, f, indent=4)
        
    writer = SummaryWriter(log_dir=log_dir)
    
    base_env = gym.make(env_id)
    env = WarehouseAnalyticsWrapper(base_env, reward_shaping=config_dict.get("reward_shaping", None))
    
    num_agents = len(env.action_space)
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    # 1. Decentralized Actor
    actor = MAPPO_Actor(obs_dim + num_agents, action_dim).to(device)
    # 2. Centralized Critic
    critic = MAPPO_Critic(obs_dim * num_agents).to(device)
    
    actor_opt = optim.Adam(actor.parameters(), lr=actor_lr)
    critic_opt = optim.Adam(critic.parameters(), lr=critic_lr)
    
    current_phase = -1
    
    for it in range(1, iterations + 1):
        if config_dict.get("reward_shaping", {}).get("curriculum_learning", False):
            progress = it / iterations
            if progress <= 0.33:
                target_env_id = env_id.replace("-v2", "-easy-v2")
                phase = 1
            elif progress <= 0.66:
                target_env_id = env_id
                phase = 2
            else:
                target_env_id = env_id.replace("-v2", "-hard-v2")
                phase = 3
                
            if phase != current_phase:
                print(f"[{env_id}] Curriculum Phase {phase}: Switching to {target_env_id}")
                try:
                    env.close()
                except Exception:
                    pass
                base_env = gym.make(target_env_id)
                env = WarehouseAnalyticsWrapper(base_env, reward_shaping=config_dict.get("reward_shaping", None))
                current_phase = phase
                
        obs, info = env.reset()
        
        batch_obs = []
        batch_joint_obs = []
        batch_actions = []
        batch_log_probs = []
        batch_rewards = []
        batch_dones = []
        batch_values = []
        batch_masks = []
        
        for step in range(num_steps):
            # Compute Action Masking
            masks = get_action_masks(env)
            batch_masks.append(masks)
            
            aug_obs = get_augmented_obs(obs, num_agents)
            joint_obs = np.concatenate(obs)
            
            aug_obs_tensor = torch.tensor(aug_obs, dtype=torch.float32).to(device)
            joint_obs_tensor = torch.tensor(joint_obs, dtype=torch.float32).to(device).unsqueeze(0)
            masks_tensor = torch.tensor(np.array(masks), dtype=torch.float32).to(device)
            
            with torch.no_grad():
                # Pass masks to Actor forward call
                features = actor.net(aug_obs_tensor)
                logits = actor.action_head(features)
                masked_logits = logits.masked_fill(masks_tensor == 0, -1e10)
                
                dist = torch.distributions.Categorical(logits=masked_logits)
                actions = dist.sample()
                log_probs = dist.log_prob(actions)
                
                value = critic(joint_obs_tensor).squeeze()
                
            batch_obs.append(aug_obs)
            batch_joint_obs.append(joint_obs)
            batch_actions.append(actions.cpu().numpy())
            batch_log_probs.append(log_probs.cpu().numpy())
            batch_values.append(value.cpu().numpy())
            
            next_obs, rewards, term, trunc, info = env.step(actions.cpu().numpy().tolist())
            done = term or trunc
            
            batch_rewards.append(np.mean(rewards))
            batch_dones.append(done)
            
            obs = next_obs
            if done:
                obs, info = env.reset()
                
        # Value Bootstrapping
        joint_obs = np.concatenate(obs)
        joint_obs_tensor = torch.tensor(joint_obs, dtype=torch.float32).to(device).unsqueeze(0)
        with torch.no_grad():
            next_value = critic(joint_obs_tensor).squeeze().cpu().numpy()
            
        next_values = batch_values[1:] + [next_value]
        
        advantages = compute_gae(batch_rewards, batch_values, next_values, batch_dones, gamma, lam)
        advantages = torch.tensor(np.array(advantages), dtype=torch.float32).to(device)
        returns = advantages + torch.tensor(np.array(batch_values), dtype=torch.float32).to(device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert batches
        b_obs = torch.tensor(np.array(batch_obs), dtype=torch.float32).to(device).view(-1, obs_dim + num_agents)
        b_joint_obs = torch.tensor(np.array(batch_joint_obs), dtype=torch.float32).to(device)
        b_actions = torch.tensor(np.array(batch_actions), dtype=torch.int64).to(device).view(-1)
        b_log_probs = torch.tensor(np.array(batch_log_probs), dtype=torch.float32).to(device).view(-1)
        b_masks = torch.tensor(np.array(batch_masks), dtype=torch.float32).to(device).view(-1, action_dim)
        
        b_returns = returns.unsqueeze(1).repeat(1, num_agents).view(-1)
        b_advantages = advantages.unsqueeze(1).repeat(1, num_agents).view(-1)
        
        # PPO Update
        for _ in range(ppo_epochs): # epochs
            # Recompute masks logic for log probs
            features = actor.net(b_obs)
            logits = actor.action_head(features)
            masked_logits = logits.masked_fill(b_masks == 0, -1e10)
            
            dist = torch.distributions.Categorical(logits=masked_logits)
            new_log_probs = dist.log_prob(b_actions)
            entropy = dist.entropy().mean()
            
            ratio = torch.exp(new_log_probs - b_log_probs)
            surr1 = ratio * b_advantages
            surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * b_advantages
            actor_loss = -torch.min(surr1, surr2).mean() - entropy_coef * entropy
            
            actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            actor_opt.step()
            
            values = critic(b_joint_obs).squeeze()
            critic_loss = nn.MSELoss()(values, returns)
            
            critic_opt.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            critic_opt.step()
            
        mean_reward = np.mean(batch_rewards)
        writer.add_scalar('Reward/Mean_Rollout_Reward', mean_reward, it)
        writer.add_scalar('Loss/Actor', actor_loss.item(), it)
        writer.add_scalar('Loss/Critic', critic_loss.item(), it)
        
        if it % 100 == 0:
            print(f"[{env_id}] Iteration {it:4d} | Reward: {mean_reward:8.2f} | Actor Loss: {actor_loss.item():8.4f} | Critic Loss: {critic_loss.item():8.4f}")
            
    # Save final model weights in the designated directory
    torch.save(actor.state_dict(), os.path.join(base_dir, "mappo_actor_model.pt"))
    torch.save(critic.state_dict(), os.path.join(base_dir, "mappo_critic_model.pt"))
    writer.close()
    print(f"[{env_id}] Training successfully complete. Models & TensorBoard data saved in {base_dir}/")

def main():
    print("Loading external configuration from training_config.json...")
    with open("training_config.json", "r") as f:
        config_dict = json.load(f)
        
    configs = config_dict.get("environments", [])
    
    # Generate a single run timestamp for batch tracking
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("Starting Overnight Batch Training Sequence...")
    for config in configs:
        train_config(config, config_dict, timestamp)
    print("All configurations successfully trained. Pipeline Complete.")

if __name__ == "__main__":
    main()
