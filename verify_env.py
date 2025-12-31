import os
import gymnasium as gym
import imageio
import rware

def main():
    env = gym.make("rware-tiny-2ag-v2", render_mode="rgb_array")
    obs, info = env.reset()
    frames = []
    print("Running random actions for 200 steps...")
    for step in range(1, 201):
        frame = env.render()
        if frame is not None:
            frames.append(frame)
        action = env.action_space.sample()
        obs, rewards, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()
    if frames:
        os.makedirs("outputs", exist_ok=True)
        imageio.mimsave("outputs/random_interaction.gif", frames, fps=10)
        print("Saved outputs/random_interaction.gif")
    env.close()

if __name__ == "__main__":
    main()
