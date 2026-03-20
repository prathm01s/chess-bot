import gymnasium as gym


class WarehouseAnalyticsWrapper(gym.Wrapper):
    """
    Custom Gymnasium Wrapper for the Multi-Robot Warehouse (RWARE) environment.
    Hooks into the step function to calculate and track collisions,
    stagnation (deadlocks), and custom reward modifications.
    """
    def __init__(self, env, reward_shaping=None):
        super().__init__(env)
        self.reward_shaping = reward_shaping or {
            "collision_penalty": -0.1,
            "stagnation_penalty": 0.0,
            "stagnation_threshold": 10,
            "step_penalty": -0.01,
            "delivery_reward_multiplier": 1.0
        }
        self.agent_positions = {}
        self.stagnation_counters = {}
        self.total_collisions = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.total_collisions = 0
        self.agent_positions = {}
        self.stagnation_counters = {}

        for i, agent in enumerate(self.env.unwrapped.agents):
            self.agent_positions[i] = (agent.x, agent.y)
            self.stagnation_counters[i] = 0

        return obs, info

    def step(self, action):
        obs, rewards, terminated, truncated, info = self.env.step(action)

        unwrapped_env = self.env.unwrapped
        individual_rewards = list(rewards)
        current_deadlocks = 0

        for i, agent in enumerate(unwrapped_env.agents):
            curr_pos = (agent.x, agent.y)
            prev_pos = self.agent_positions.get(i, curr_pos)

            # apply delivery reward multiplier
            if rewards[i] > 0:
                individual_rewards[i] *= self.reward_shaping.get("delivery_reward_multiplier", 1.0)

            # collision detection
            if action[i] == 1 and curr_pos == prev_pos:
                individual_rewards[i] += self.reward_shaping.get("collision_penalty", -0.1)
                self.total_collisions += 1

            # step penalty
            individual_rewards[i] += self.reward_shaping.get("step_penalty", -0.01)

            # stagnation / deadlocks
            is_at_delivery = (curr_pos in unwrapped_env.goals)

            if curr_pos == prev_pos:
                self.stagnation_counters[i] += 1
            else:
                self.stagnation_counters[i] = 0

            stag_thresh = self.reward_shaping.get("stagnation_threshold", 10)
            if self.stagnation_counters[i] > stag_thresh and not is_at_delivery:
                current_deadlocks += 1
                individual_rewards[i] += self.reward_shaping.get("stagnation_penalty", 0.0)

            self.agent_positions[i] = curr_pos

        info['total_collisions'] = self.total_collisions
        info['current_deadlocks'] = current_deadlocks
        info['individual_rewards'] = individual_rewards
        info['true_deliveries'] = sum(1 for r in rewards if r > 0)

        return obs, individual_rewards, terminated, truncated, info
