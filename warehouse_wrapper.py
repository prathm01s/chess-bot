import gymnasium as gym


class WarehouseAnalyticsWrapper(gym.Wrapper):
    """
    Custom wrapper for RWARE to track collision and stagnation metrics.
    """
    def __init__(self, env):
        super().__init__(env)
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

            # basic collision detection
            if action[i] == 1 and curr_pos == prev_pos:
                self.total_collisions += 1

            # stagnation tracking
            if curr_pos == prev_pos:
                self.stagnation_counters[i] += 1
            else:
                self.stagnation_counters[i] = 0

            if self.stagnation_counters[i] > 10:
                current_deadlocks += 1

            self.agent_positions[i] = curr_pos

        info['total_collisions'] = self.total_collisions
        info['current_deadlocks'] = current_deadlocks
        info['individual_rewards'] = individual_rewards

        return obs, individual_rewards, terminated, truncated, info
