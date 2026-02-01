import torch
import numpy as np
import gymnasium as gym

import rware
from warehouse_wrapper import WarehouseAnalyticsWrapper
from models import ActorCriticNetwork
from train_shared import get_augmented_obs
from baselines import RandomBaseline

def evaluate_policy(env, policy, num_agents, num_episodes=20, is_neural=False):
    total_deliveries = 0
    total_steps = 0
    total_collisions = 0
    total_deadlocks = 0
    
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        steps = 0
        ep_deadlocks = 0
        
        while not done:
            if is_neural:
                # Augment the observation and batch it for the shared network
                aug_obs_tensor = get_augmented_obs(obs, num_agents).to(policy.device)
                with torch.no_grad():
                    # Deterministic action selection using the argmax of logits
                    features = policy.shared_net(aug_obs_tensor)
                    logits = policy.actor_head(features)
                    actions_tensor = torch.argmax(logits, dim=-1)
                actions = actions_tensor.cpu().numpy().tolist()
            else:
                actions = policy.act(obs, env)
                
            obs, rewards, terminated, truncated, info = env.step(actions)
            done = terminated or truncated
            steps += 1
            
            # RWARE assigns +1.0 (or +0.5) base reward for deliveries.
            # Our wrapper applies minor penalties (-0.1, -0.01). 
            # If the penalized reward exceeds 0.5, it safely indicates a delivery.
            deliveries_this_step = sum(1 for r in rewards if r > 0.5)
            total_deliveries += deliveries_this_step
            
            # Deadlocks are measured per-step in the wrapper, so we sum them.
            ep_deadlocks += info.get('current_deadlocks', 0)
            
        total_steps += steps
        # Collisions are already cumulatively tracked in the wrapper per episode
        total_collisions += info.get('total_collisions', 0)
        total_deadlocks += ep_deadlocks
        
    return {
        "avg_deliveries": total_deliveries / num_episodes,
        "avg_steps": total_steps / num_episodes,
        "avg_collisions": total_collisions / num_episodes,
        "avg_deadlocks": total_deadlocks / num_episodes
    }

def main():
    env_id = "rware-tiny-2ag-v2"
    base_env = gym.make(env_id)
    env = WarehouseAnalyticsWrapper(base_env)
    
    num_agents = len(env.action_space)
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n
    
    # 1. Evaluate Random Baseline
    print("Evaluating Random Baseline Policy...")
    random_policy = RandomBaseline(env.action_space)
    random_metrics = evaluate_policy(env, random_policy, num_agents, num_episodes=20, is_neural=False)
    
    # 2. Evaluate Trained Shared PPO Policy
    print("Evaluating Trained Shared PPO Policy...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCriticNetwork(obs_dim + num_agents, action_dim).to(device)
    
    model_path = "outputs/shared_ppo_model.pt"
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Successfully loaded model weights from {model_path}.")
    except FileNotFoundError:
        print(f"Warning: {model_path} not found. Using untrained weights for comparison.")
        
    model.eval()
    model.device = device
    ppo_metrics = evaluate_policy(env, model, num_agents, num_episodes=20, is_neural=True)

    # 3. Print Final Summary Comparison
    print("\n" + "="*80)
    print(f"{'Metric':<35} | {'Random Baseline':<20} | {'Shared PPO Policy':<20}")
    print("="*80)
    print(f"{'Avg Task Success (Deliveries)':<35} | {random_metrics['avg_deliveries']:<20.2f} | {ppo_metrics['avg_deliveries']:<20.2f}")
    print(f"{'Avg Steps to Completion':<35} | {random_metrics['avg_steps']:<20.2f} | {ppo_metrics['avg_steps']:<20.2f}")
    print(f"{'Avg Collision Rate':<35} | {random_metrics['avg_collisions']:<20.2f} | {ppo_metrics['avg_collisions']:<20.2f}")
    print(f"{'Total Deadlock Occurrences (Avg)':<35} | {random_metrics['avg_deadlocks']:<20.2f} | {ppo_metrics['avg_deadlocks']:<20.2f}")
    print("="*80)

if __name__ == "__main__":
    main()
