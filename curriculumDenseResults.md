# Curriculum Learning & Dense Rewards Results

I ran an evaluation to see if combining Curriculum Learning Progression and Dense Pathfinding Rewards (my A* Proxy) would finally break the "0 deliveries" plateau on the `rware-tiny-2ag-v2` environment.

## The Theory
Given how incredibly sparse the RWARE environment is, I figured the baseline policy was destined to fail unless I guided it.
1. **Curriculum Learning:** By starting the training loop in `rware-tiny-2ag-easy-v2` (which spawns a ton of requested shelves across the grid), the probability of the agents accidentally bumping into a target approaches 100%. They'd learn the pick-up mechanics early, and retain them as the environment got harder.
2. **Dense Pathfinding:** By calculating the Manhattan Distance to the active target on every single timestep and injecting micro-rewards (`+0.01`) for moving closer, the agent should just follow the breadcrumbs straight to the shelves.

## 50-Episode Benchmark Results
*Note: My server crashed during this run, so I had to cap the training session to 2,000 iterations instead of my usual 10,000 just to guarantee it finished.*

| Environment | Avg Deliveries | Avg Collisions | Avg Deadlocks | Avg Steps |
|-------------|----------------|----------------|---------------|-----------|
| `rware-tiny-2ag-v2` | **0.00** | 0.14 | 0.00 | 500.00 |

## What Happened
**The agents still achieved 0.00 deliveries.** 

The good news is that collisions and deadlocks are basically zero. My Action Masking and stagnation penalties are working perfectly to prevent traffic jams. 

But why did the new features fail to get deliveries?
1. **Not Enough Training Time:** Curriculum learning is great, but 2,000 iterations divided across 3 escalating difficulty phases was just not enough time for the PPO network to actually converge. 
2. **Reward Cancellation:** I messed up the math on my micro-rewards. The `dense_reward_step` was `+0.01` but my baseline `step_penalty` was `-0.01`. So when an agent moved *towards* a target, the net reward was exactly `0.00`. When moving *away*, it was `-0.02`. The network realized standing perfectly still (net `-0.01` per step) was mathematically safer than trying to explore and risking the `-0.02` penalty for taking a wrong turn.

I need to re-run this pipeline for a full 10,000 iterations and boost the `dense_reward_step` to `+0.05` to create an actual positive incentive for moving in the right direction.
