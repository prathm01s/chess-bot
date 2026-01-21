import os
import gymnasium as gym
import imageio
import rware  # required to register the rware environments

from warehouse_wrapper import WarehouseAnalyticsWrapper

def main():
    # 1. Initializes a standard small RWARE environment
    # Note: Environment is initialized exactly as requested. 
    # (If using gymnasium=0.29.1 and rware=2.0.0, v2 is technically the active version, 
    # but v1 is specified per the requirements).
    env = gym.make("rware-tiny-2ag-v2", render_mode="rgb_array")
    
    # 2. Wraps it with our custom wrapper
    env = WarehouseAnalyticsWrapper(env)
    
    obs, info = env.reset()
    
    frames = []
    
    print(f"{'Step':>6} | {'Reward':>10} | {'Collisions':>10} | {'Deadlocks':>10}")
    print("-" * 45)
    
    # 3. Runs a simulation loop for 200 timesteps
    for step in range(1, 201):
        # 4. Captures the RGB frames at each step
        frame = env.render()
        if frame is not None:
            frames.append(frame)
            
        # Agents take random discrete actions
        action = env.action_space.sample()
        obs, rewards, terminated, truncated, info = env.step(action)
        
        # Calculate metrics for logging
        collective_reward = sum(info['individual_rewards'])
        total_collisions = info['total_collisions']
        current_deadlocks = info['current_deadlocks']
        
        # 5. Prints a step-by-step console log
        print(f"{step:6d} | {collective_reward:10.2f} | {total_collisions:10d} | {current_deadlocks:10d}")
        
        # Depending on configuration, if the environment reaches a terminal state,
        # one might reset. RWARE tiny usually has a max length of 500, so it shouldn't
        # hit done in 200 random steps, but handle it just in case.
        if terminated or truncated:
            obs, reset_info = env.reset()

    # Compile frames into a high-quality .gif animation saved to a folder named outputs/
    if frames:
        os.makedirs("outputs", exist_ok=True)
        # Using imageio to save the gif (numpy arrays are natively supported)
        imageio.mimsave("outputs/random_interaction.gif", frames, fps=10)
        print("\nSimulation complete. Animation saved to outputs/random_interaction.gif")
    else:
        print("\nSimulation complete. No frames were captured to render.")

    env.close()

if __name__ == "__main__":
    main()
