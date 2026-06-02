import os
import json
import itertools
import numpy as np
import torch
import gymnasium as gym

import rware
from warehouse_wrapper import WarehouseAnalyticsWrapper
from mappo_train import MAPPOTrainer, MAPPORolloutBuffer, get_action_masks, get_augmented_obs

def evaluate_config(lr, ent_coef, gamma, num_iterations=20, num_steps=128):
    """
    Evaluates a specific hyperparameter configuration by training a fresh 
    MAPPO model for a short sweep and aggregating performance metrics.
    """
    env_id = "rware-tiny-2ag-v2"
    base_env = gym.make(env_id)
    env = WarehouseAnalyticsWrapper(base_env)
    
    num_agents = len(env.action_space)
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].n
    joint_obs_dim = obs_dim * num_agents
    
    buffer = MAPPORolloutBuffer(num_agents, num_steps, obs_dim, joint_obs_dim, action_dim)
    trainer = MAPPOTrainer(num_agents, obs_dim, joint_obs_dim, action_dim, 
                           lr=lr, ent_coef=ent_coef, gamma=gamma)
                           
    obs, info = env.reset()
    done = False
    
    total_deliveries = 0
    total_collisions = 0
    total_deadlocks = 0
    
    for iteration in range(1, num_iterations + 1):
        for step in range(num_steps):
            masks = get_action_masks(env)
            joint_obs = np.concatenate(obs, axis=0)
            
            aug_obs_list = get_augmented_obs(obs, num_agents)
            aug_obs_tensor = torch.tensor(aug_obs_list, dtype=torch.float32).to(trainer.device)
            masks_tensor = torch.tensor(np.array(masks), dtype=torch.float32).to(trainer.device)
            joint_obs_tensor = torch.tensor(joint_obs, dtype=torch.float32).unsqueeze(0).to(trainer.device)
            
            with torch.no_grad():
                team_value = trainer.critic(joint_obs_tensor).squeeze(0).cpu().numpy()[0]
                actions_tensor, log_probs_tensor, _ = trainer.actor(aug_obs_tensor, masks_tensor)
                
            actions = actions_tensor.cpu().numpy().tolist()
            log_probs = log_probs_tensor.cpu().numpy().tolist()
            
            next_obs, rewards, terminated, truncated, info = env.step(actions)
            done = terminated or truncated
            
            # Any penalized reward > 0.5 implies a true +1.0 base delivery reward
            deliveries_this_step = sum(1 for r in rewards if r > 0.5)
            total_deliveries += deliveries_this_step
            total_deadlocks += info.get('current_deadlocks', 0)
            
            buffer.store(obs, masks, joint_obs, actions, log_probs, rewards, team_value, done)
            obs = next_obs
            
            if done:
                total_collisions += info.get('total_collisions', 0)
                obs, info = env.reset()
                done = False
                
        next_joint_obs = np.concatenate(obs, axis=0)
        trainer.update(buffer, next_joint_obs, float(done))
        buffer.clear()
        
    # Append the remaining episode collisions securely
    total_collisions += info.get('total_collisions', 0)
    env.close()
    
    # Defining a composite score: maximize deliveries, minimize collisions & deadlocks
    score = total_deliveries - (0.1 * total_collisions) - (0.05 * total_deadlocks)
    
    return {
        "deliveries": total_deliveries,
        "collisions": total_collisions,
        "deadlocks": total_deadlocks,
        "score": score
    }

def main():
    print("Initiating Automated MAPPO Hyperparameter Grid Search...\n")
    
    lrs = [1e-4, 3e-4]
    ent_coefs = [0.01, 0.05]
    gammas = [0.95, 0.99]
    
    configs = list(itertools.product(lrs, ent_coefs, gammas))
    results = []
    
    print(f"{'LR':<8} | {'Ent':<6} | {'Gamma':<6} | {'Deliveries':<10} | {'Collisions':<10} | {'Deadlocks':<10} | {'Score':<10}")
    print("-" * 80)
    
    best_config = None
    best_score = -float('inf')
    
    for lr, ent, gamma in configs:
        metrics = evaluate_config(lr, ent, gamma)
        res = {
            "lr": lr,
            "ent_coef": ent,
            "gamma": gamma,
            **metrics
        }
        results.append(res)
        
        print(f"{lr:<8} | {ent:<6} | {gamma:<6} | {metrics['deliveries']:<10} | {metrics['collisions']:<10} | {metrics['deadlocks']:<10} | {metrics['score']:<10.2f}")
        
        if metrics['score'] > best_score:
            best_score = metrics['score']
            best_config = res
            
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/tuning_results.json", "w") as f:
        json.dump({
            "all_results": results,
            "best_config": best_config
        }, f, indent=4)
        
    print(f"\nTuning successfully complete! Results saved to outputs/tuning_results.json.")
    print(f"Optimal Configuration Discovered: LR={best_config['lr']}, Ent={best_config['ent_coef']}, Gamma={best_config['gamma']}")

if __name__ == "__main__":
    main()
