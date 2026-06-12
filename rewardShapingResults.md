# Reward Shaping Evaluation Results

I ran some benchmarks to see if tweaking the reward shaping could fix the "Lazy Agent" problem where the robots just stood perfectly still to avoid collisions. I wanted to heavily penalize stagnation (standing still) and increase the reward for successful deliveries.

## The Hypothesis
In my earlier tests, the agents figured out that doing nothing gave them a steady `0.0` cumulative reward, which was better than the massive `-1.0` penalty they'd get if they accidentally bumped into each other. Since deliveries are super rare to discover randomly, they just gave up.

So, I tried this config to force them to move:
```json
"reward_shaping": {
    "collision_penalty": -0.02,
    "stagnation_penalty": -0.05,
    "stagnation_threshold": 5,
    "step_penalty": -0.01,
    "delivery_reward_multiplier": 2.0
}
```
*The idea was to make the collision penalty much smaller than the stagnation penalty. Standing still is now mathematically worse than accidentally crashing.*

## 50-Episode Benchmark Results

| Environment | Avg Deliveries | Avg Collisions | Avg Deadlocks | Avg Steps |
|-------------|----------------|----------------|---------------|-----------|
| `rware-tiny-2ag-v2` | **0.00** | 0.00 | 0.00 | 500.00 |
| `rware-small-4ag-v2`| **0.00** | 40.48 | 1188.66 | 500.00 |
| `rware-medium-6ag-v2`| **0.00** | 1.22 | 436.76 | 500.00 |
| `rware-large-10ag-v2`| **0.00** | 633.62 | 2652.54 | 500.00 |

## What Happened

### 1. The "Frantic but Clueless" Agent Problem
The hypothesis fundamentally failed to increase deliveries. However, it *did* succeed in breaking the lazy equilibrium. Because standing still now accrued a heavy `-0.05` penalty, the agents started moving constantly. 

But because the delivery sequence is so complex, they still couldn't figure out the task within my 1,000-iteration training window. Instead of standing still, they learned to frantically move around aimlessly.

### 2. Explosion of Deadlocks and Collisions
In the denser environments (`small` and `large`), this frantic movement led to catastrophic outcomes. The agents constantly bumped into each other because they were moving rapidly with no coordinated goal. 
- In `rware-large-10ag-v2`, there was an average of **633 collisions** and **2652 deadlocks** per episode! The warehouse turned into a chaotic traffic jam.
- In `rware-tiny-2ag-v2`, there were 0 collisions, meaning the 2 agents had enough space to just drive in circles without hitting each other, thus avoiding both the stagnation penalty and the collision penalty. Still no deliveries.
