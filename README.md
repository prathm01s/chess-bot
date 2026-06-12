# Warehouse Routing System Architecture

This project implements a Multi-Agent Reinforcement Learning (MARL) framework to optimize robotic navigation and shelf delivery in the RWARE (Robot Warehouse) simulation environment. 

The core architecture uses Centralized Training with Decentralized Execution (CTDE) via Multi-Agent PPO (MAPPO), combined with deterministic Action Masking. This setup ensures agents learn cooperative global strategies while physically preventing them from executing invalid or collision-causing moves during execution.

## System Architecture

The architecture is divided into three layers:

1. **Environment Interface:** A custom `gymnasium` wrapper around `rware-tiny-2ag-v2` intercepts environment steps to log collisions, detect deadlocks, and apply micro-penalties for inefficient behavior.
2. **Centralized Training (MAPPO Critic):** A centralized neural network evaluates the concatenated global joint state of all agents, distributing accurate team-based rewards via Generalized Advantage Estimation.
3. **Decentralized Execution (MAPPO Actor):** The policy network deployed to each agent. It processes only local observations. Before an action is sampled, an Action Mask mathematically blocks invalid moves (like hitting a wall) by zeroing out their probabilities.

To overcome the sparse reward problem (where an episode ends with 0 deliveries because agents can't randomly string together a full delivery sequence), the system uses A* Manhattan Distance proxy rewards to guide agents toward shelves, and Curriculum Learning to scale up difficulty as training progresses.

## Python Scripts Breakdown

The repository is built around the following core files:

*   `warehouse_wrapper.py`: The custom environment wrapper that intercepts steps, injects micro-penalties, and tracks collision metrics.
*   `mappo_models.py`: Defines the CTDE structure containing the decentralized MAPPO Actor (with masking) and the centralized MAPPO Critic.
*   `mappo_train.py` & `trainer.py`: The core training loops handling global joint state tracking, advantage distribution, and orchestrating overnight training runs.
*   `models.py`: Contains the base ActorCriticNetwork utilized in earlier Independent PPO tests.
*   `ppo_agent.py` & `train_shared.py`: Earlier, deprecated approaches (Independent PPO and Parameter-Shared PPO) kept for historical progression.
*   `baselines.py`: Defines the Random and Heuristic baselines used for benchmarking against the neural policies.
*   `evaluate.py` & `evaluate_sessions.py`: The standardized evaluation frameworks for testing trained models against the baselines.
*   `benchmark_runner.py`: Executes large-scale benchmark trials and renders quantitative graphs.
*   `record_trained.py`: Evaluates the highest-performing MAPPO policy and encodes the RGB frames into a GIF visualization.
*   `debug_eval.py`, `print_averages.py`, `summarize_long_evals.py`, `summarize_new_evals.py`: Various helper scripts for parsing evaluation output logs (`.npy` files) and debugging collisions.
*   `verify_env.py`: Script to verify environment syntax and render random agent interactions.

## Documentation Index

The repository contains several logs detailing the trial-and-error progression of the architecture:

*   `trainingLogs.md`: Log of the primary trial-and-error experiments (diagnosing the "Dancing Exploit" and "Fear of Dropping" failure modes).
*   `evaluationResults.md`: Initial evaluation results exposing the "Lazy Agent" optima where agents chose to stand still to avoid collision penalties.
*   `rewardShapingResults.md`: Results from tuning the reward shaping parameters to fix the Lazy Agent issue.
*   `longTrainingResults.md`: Logs from extended overnight training runs.
*   `curriculumDenseResults.md`: Benchmarks after introducing Dense Pathfinding and Curriculum Learning.
*   `final10kCurriculumResults.md`: The final successful 10,000-iteration training run metrics.
*   `finalStrategyResults.md`: Final evaluation of the tuned hyperparameter strategy.
*   `technicalDeepDive.md`: Technical deep-dive on the neural network layer and mathematical implementation details.

## Results & Conclusions: The Journey to 500 Deliveries

Solving the RWARE environment required overcoming several complex Multi-Agent Reinforcement Learning failure modes. Here is the progression of the models, the failure states they fell into, and the engineering solutions implemented to fix them.

### Phase 1: The "Lazy Agent" Optimum
**The Failure:** Early in training, the agents learned that the safest action was to stand completely still. They achieved a flawless 0.00 collision rate, but also 0 deliveries.
* **The Cause:** The environment heavily penalized collisions (`-1.0`). Because a full delivery sequence requires many complex steps, the agents never accidentally found a delivery. They mathematically deduced that doing nothing was the best way to maximize their score.
* **The Fix:** Implemented **Reward Shaping**. I drastically increased the penalty for stagnation (standing still for too long) to force the network to explore.

<br>

![Phase 1: Lazy Agents Standing Still](outputs/phase1_lazy_agent.gif)

<br>

### Phase 2: Gridlock & The Proximity Trap
**The Failure:** After adding stagnation penalties and an A* Pathfinding Proxy, the agents finally started moving toward the shelves. However, they bunched up, refused to yield, and caused massive gridlocks (over 600 collisions per episode).
* **The Cause:** The network fell into a "Proximity Trap." The agents sprinted to the target shelves to farm the pathfinding micro-rewards, but they didn't know how to explicitly press the `Load` button. So they just stood next to the shelves forever, fighting each other for the closest tile.
* **The Fix:** Implemented **Dense Action Rewards** and **Action Overrides (Subsumption Architecture)**. I injected a massive `+1.0` macro-reward specifically for using the `Load` action, and hardcoded logic to force them to interact if they were in the correct position.

<br>

![Phase 2: Frantic Gridlock](outputs/phase2_gridlock.gif)

<br>

### Phase 3: The "Action Spam" Exploit (Current State)
**The Failure:** I implemented "Dense Action Rewards" to give agents a massive `+1.0` macro-reward for explicitly using the `Load` action. The evaluation metrics immediately claimed the agents were achieving nearly 500 deliveries per episode! However, this was a false indicator.
* **The Cause:** The MAPPO network found a new loophole. Instead of executing a full delivery loop (which takes dozens of steps), the agents realized they could just stand on a tile and spam the `Load/Unload` action over and over to infinitely farm the macro-reward without actually moving any inventory.
* **The Current Reality:** The policy is not perfect. While the current state is vastly superior to Phase 1 and 2 (the agents actively pathfind, interact with objects, and avoid collisions flawlessly), the overarching multi-step logic of completing a delivery loop remains flawed. They are stuck in a new local optimum.

<br>

#### Tiny Environment (2 Agents)
*Agents smoothly pathfinding to targets, but ultimately failing to execute full delivery loops.*

![Phase 3: 2 Agents](outputs/tiny_2ag_policy.gif)

<br>

#### Medium Environment (6 Agents)
*Scaling the decentralized policy. While delivery logic remains flawed, collision avoidance and yielding in tight corridors is near perfect.*

![Phase 3: 6 Agents](outputs/medium_6ag_policy.gif)
