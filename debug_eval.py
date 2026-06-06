import torch
import numpy as np
import gymnasium as gym
import json

from warehouse_wrapper import WarehouseAnalyticsWrapper
from mappo_models import MAPPO_Actor
from trainer import get_action_masks, get_augmented_obs

def test():
    device = torch.device("cpu")
    env_id = "rware-tiny-2ag-v2"
    base_env = gym.make(env_id)
    
    with open("saved_sessions/rware-tiny-2ag-v2_20260611_204502/training_config.json", "r") as f:
        config = json.load(f)
        
    env = WarehouseAnalyticsWrapper(base_env, reward_shaping=config.get("reward_shaping"))
    
    num_agents = 2
    obs_dim = env.observation_space[0].shape[0]
    action_dim = 5
    
    policy = MAPPO_Actor(obs_dim + num_agents, action_dim).to(device)
    policy.load_state_dict(torch.load("saved_sessions/rware-tiny-2ag-v2_20260611_204502/mappo_actor_model.pt", map_location=device))
    policy.eval()
    
    obs, info = env.reset()
    
    for step in range(50):
        masks = get_action_masks(env)
        aug_obs = get_augmented_obs(obs, num_agents)
        aug_obs_tensor = torch.tensor(aug_obs, dtype=torch.float32).to(device)
        masks_tensor = torch.tensor(np.array(masks), dtype=torch.float32).to(device)
        
        with torch.no_grad():
            features = policy.net(aug_obs_tensor)
            logits = policy.action_head(features)
            masked_logits = logits.masked_fill(masks_tensor == 0, -1e10)
            actions_tensor = torch.argmax(masked_logits, dim=-1)
            
        actions = actions_tensor.cpu().numpy().tolist()
        
        print(f"Step {step}")
        for i, agent in enumerate(env.unwrapped.agents):
            pos = (agent.x, agent.y)
            is_carrying = getattr(agent, 'carrying_shelf', False)
            if is_carrying:
                is_carrying = True
            print(f"  Agent {i} | Pos: {pos} | Carrying: {is_carrying} | Mask: {masks[i]} | Action: {actions[i]}")
            
        obs, rewards, term, trunc, info = env.step(actions)
        print(f"  Rewards: {rewards}")
        print(f"  True Deliveries: {info.get('true_deliveries', 0)}")
        
        if term or trunc:
            print("Episode ended.")
            break

test()
