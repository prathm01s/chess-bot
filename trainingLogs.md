# Training Iteration Logs

I kept a log of all the trial-and-error runs I went through to get the MAPPO network working properly on the `rware-tiny-2ag-v2` environment. I ran several 10,000 iteration overnight runs and logged the weird behaviors the AI came up with.

## Trial 1: The Dancing Exploit
**Config:**
- `unload_penalty`: -1.0
- `dense_reward_step`: 0.05
- `dense_penalty_step`: -0.01

**Result:** 0.00 Deliveries

**What happened:** 
The agents found a massive exploit in my A* dense reward shaping. By taking one step toward the shelf (+0.05) and one step backward (-0.01), they realized they could farm a net positive +0.04 reward forever without actually doing any work. They just danced in place.

**The Fix:** 
I had to make the `dense_penalty_step` -0.05 so it exactly offset the forward step reward, forcing them to actually complete the delivery if they wanted points.

## Trial 2: The Fear of Dropping
**Config:**
- `dense_penalty_step`: -0.05
- `unload_penalty`: -1.0

**Result:** 0.00 Deliveries

**What happened:** 
Once I patched the dancing exploit, the agents started navigating to the shelves perfectly. But they never delivered them. I realized the -1.0 `unload_penalty` was so harsh that the network was terrified of trying Action 4 (Load/Unload). They knew picking up shelves was good, but dropping them randomly ruined their score, so they just held onto them forever.

**The Fix:** 
I implemented Action Overriding (Subsumption Architecture). Instead of forcing the neural network to learn the exact physics button presses, I modified `trainer.py` to use Action Masking. If an agent is standing on a shelf, it forces a Load action. If it's on a goal, it forces an Unload.

## Trial 3: The Invisible Forcefield
**Config:**
- Subsumption Architecture added

**Result:** 0.00 Deliveries, 30.1 Deadlocks

**What happened:**
The override logic worked, but I introduced a bug in my boundary mask that banned agents from stepping onto `y = 10`. Since the delivery goals are located exactly at `y = 10`, my mask essentially built an invisible wall right in front of the goals. The agents kept ramming into the invisible wall trying to deliver, causing massive deadlocks.

**The Fix:**
I added explicit coordinate exceptions for `env.goals` in the boundary checker.

## Trial 4: Pathfinding Gridlock
**Config:**
- Fixed Boundary Mask
- `collision_penalty`: -0.02

**Result:** 1.20 Deliveries, 257.7 Collisions

**What happened:**
They finally completed full deliveries! But the episodes were a mess of gridlock. If two agents met in a hallway, yielding required stepping backwards (-0.05 penalty). But colliding only cost them -0.02. So mathematically, it was cheaper for them to just repeatedly smash into each other than to yield the right-of-way.

**The Fix:**
I cranked the `collision_penalty` up to -0.20 to guarantee they prefer stepping backward over crashing.

## Final Trial: Success
**Config:**
- `collision_penalty`: -0.20

**Result:** 1.12 Deliveries, 0.26 Collisions, 55.20 Deadlocks

**What happened:**
They solved it. The massive collision penalty completely wiped out the gridlock (collisions dropped from 257 down to 0.26). The network successfully used the Action Overrides to mechanically pick up shelves, pathfind to the delivery zones using the dense proxy rewards, and drop them for the actual +2.0 environment reward. Getting over 1 full delivery cycle per episode is a huge win for a 20-minute run on this complex environment.
