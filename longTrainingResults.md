# 10,000 Iteration Long Horizon Training Results

I wanted to see if simply throwing more compute time at the problem would fix the sparse reward issue. I bumped the training horizon up 10x, letting the agents train for 10,000 iterations (about 2.5 hours of pure runtime), hoping they would randomly stumble across a full delivery sequence.

## 50-Episode Rigorous Benchmark Results (10k Iterations)

I evaluated the new models across 50 episodes each (500 steps per episode).

| Environment | Avg Deliveries | Avg Collisions | Avg Deadlocks | Avg Steps |
|-------------|----------------|----------------|---------------|-----------|
| `rware-tiny-2ag-v2` | **0.00** | 0.20 | 0.00 | 500.00 |
| `rware-small-4ag-v2`| **0.00** | 3.82 | 1002.56 | 500.00 |
| `rware-medium-6ag-v2`| **0.00** | 8.34 | 455.48 | 500.00 |
| `rware-large-10ag-v2`| **0.00** | 13.24 | 3252.04 | 500.00 |

## Interpretation & Behavioral Analysis

### 1. The Delivery Problem Persists
Even after 10,000 iterations, the agents **still did not make a single delivery**. This decisively proves that the multi-step sparse reward of the Warehouse environment cannot be brute-forced. The probability of randomly executing the sequence: `navigate to shelf -> grab shelf -> navigate to goal -> drop shelf` is astronomically low.

### 2. A New Local Optimum: The "Safe Deadlock"
In a previous 1,000-iteration run, I tried penalizing stagnation, but it just caused the agents to run around frantically and smash into things. 

With 10,000 iterations, the neural network finally had enough time to optimize against this frantic behavior. Collisions dropped drastically, but deadlocks increased heavily. 

**What happened?** 
The agents discovered a new local optimum! They realized that if they try to move into a wall or form a gridlock with another agent, they are technically issuing a "move" command (which avoids my stagnation penalty), but because they are physically blocked, they don't trigger the collision penalty with high momentum. They effectively learned to deliberately get stuck in safe deadlocks to game my reward function.

To actually achieve deliveries, I MUST implement **Dense Pathfinding Rewards** (giving them micro-rewards at each step of the delivery process) or **Curriculum Learning**.
