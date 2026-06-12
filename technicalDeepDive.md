# Technical Architecture Deep Dive

Here is the technical breakdown of how I built the Multi-Agent Pathfinding pipeline to control non-holonomic robots in the RWARE environment.

## 1. The Core Components

### A. The Environment (`rware-tiny-2ag-v2`)
- **Grid:** 11x10 warehouse floor.
- **Agents:** 2 robots operating simultaneously.
- **Actions:** 5 discrete choices (NOOP, Forward, Left, Right, Load/Unload).
- **Objective:** Navigate to a requested shelf, pick it up, deliver it to a goal zone, and drop it.

### B. The Analytics Wrapper
I built a custom wrapper (`WarehouseAnalyticsWrapper`) that sits between the environment and the neural network. It has three jobs:
1. **True Metrics Parsing:** It ignores all my custom shaped rewards and tracks the actual physical performance (true deliveries, true collisions, true deadlocks).
2. **Reward Shaping (A* Proxy):** It calculates real-time A* shortest-path trajectories for each agent to their current target and injects micro-rewards to guide them.
3. **Curriculum Logging:** It pushes all these metrics straight into TensorBoard.

### C. The Subsumption Architecture (Action Overrides)
To solve the "Fear of Dropping" phenomenon (where the neural network became terrified of pressing the Load/Unload button because of severe penalties for dropping shelves in the wrong spot), I hardcoded a Subsumption Architecture:
- **Interaction Layer:** If an agent is standing on a target shelf and isn't carrying one, the system overrides the neural network and forces it to Load. If it's on a goal and carrying a shelf, it forces an Unload.
- **Navigation Layer:** The MAPPO neural network. Because it no longer has to worry about the physics of picking up and dropping objects, the network only has to learn how to navigate the 2D grid and yield to other robots.

### D. The Reward Shaping Ecosystem
I had to tightly balance the reward shaping to prevent exploits (like agents stepping back and forth forever to farm points).
- `dense_reward_step`: +0.05 (for moving closer to target)
- `dense_penalty_step`: -0.05 (for moving away, symmetrical to prevent farming)
- `collision_penalty`: -0.20 (Massively scaled up to force agents to yield rather than crash)
- `load_reward_bonus`: +1.0
- `unload_penalty`: -1.0 (Penalizes dropping shelves in illegal zones)
- `delivery_reward_multiplier`: 2.0 (The True Reward multiplier)

### E. The Training Loop
The training loop runs in `trainer.py`.
- **Curriculum Learning:** The trainer automatically scales the difficulty overnight. It starts the agents in an empty warehouse, phases them into a sparsely populated one, and finishes in a heavily cluttered one.
- **Vectorization:** I used `ray[rllib]` (specifically the `pettingzoo` and `supersuit` wrappers) to vectorize the environments and massively speed up the PPO updates.
