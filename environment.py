# environment.py
import numpy as np
import config

class AGVEnvironment:
    def __init__(self):
        self.grid_size = config.GRID_SIZE
        self.n_agents = config.N_AGENTS
        self.max_steps = config.MAX_STEPS
        self.goal_radius = config.GOAL_RADIUS
        self.step_penalty = config.STEP_PENALTY
        self.collision_penalty = config.COLLISION_PENALTY
        self.goal_reward = config.GOAL_REWARD

        self.agents_pos = None
        self.goals_pos = None
        self.steps = 0
        self.done = False
        self.reached = None   # 记录每个AGV是否已到达目标

    def reset(self):
        """重置环境，随机生成起点和目标点（不重叠）"""
        # 生成不重叠的起点
        self.agents_pos = []
        while len(self.agents_pos) < self.n_agents:
            pos = (np.random.randint(0, self.grid_size), np.random.randint(0, self.grid_size))
            if pos not in self.agents_pos:
                self.agents_pos.append(pos)
        # 生成不重叠的目标点，且可以与起点重合？通常不重合，但允许
        self.goals_pos = []
        while len(self.goals_pos) < self.n_agents:
            pos = (np.random.randint(0, self.grid_size), np.random.randint(0, self.grid_size))
            if pos not in self.goals_pos:
                self.goals_pos.append(pos)
        self.steps = 0
        self.done = False
        self.reached = [False] * self.n_agents
        return self._get_obs(), self._get_state()

    def step(self, actions):
        """执行动作，actions为list of int，每个取值0-4"""
        self.steps += 1
        # 移动AGV
        new_positions = []
        for i, action in enumerate(actions):
            if self.reached[i]:
                # 已到达的AGV不再移动，停留在原地
                new_positions.append(self.agents_pos[i])
                continue
            x, y = self.agents_pos[i]
            if action == 0:  # 上
                y = min(y + 1, self.grid_size - 1)
            elif action == 1:  # 下
                y = max(y - 1, 0)
            elif action == 2:  # 左
                x = max(x - 1, 0)
            elif action == 3:  # 右
                x = min(x + 1, self.grid_size - 1)
            elif action == 4:  # 停止
                pass
            new_positions.append((x, y))

        # 检查碰撞：两个AGV在同一位置
        collision = False
        for i in range(self.n_agents):
            for j in range(i+1, self.n_agents):
                if new_positions[i] == new_positions[j]:
                    collision = True
                    break
            if collision:
                break

        # 更新位置
        self.agents_pos = new_positions

        # 检查到达目标
        rewards = []
        for i in range(self.n_agents):
            if self.reached[i]:
                # 已经到达，奖励为0，但需保持不碰撞
                rewards.append(0)
                continue
            dist = abs(self.agents_pos[i][0] - self.goals_pos[i][0]) + abs(self.agents_pos[i][1] - self.goals_pos[i][1])
            if dist <= self.goal_radius:
                self.reached[i] = True
                rewards.append(self.goal_reward)
            else:
                rewards.append(self.step_penalty)

        # 碰撞惩罚（对所有AGV）
        if collision:
            for i in range(self.n_agents):
                rewards[i] += self.collision_penalty

        # 判断episode结束：所有AGV到达或超时
        all_reached = all(self.reached)
        if all_reached or self.steps >= self.max_steps:
            self.done = True

        # 可选的额外信息
        info = {'reached': self.reached, 'collision': collision}
        return self._get_obs(), self._get_state(), rewards, self.done, info

    def _get_obs(self):
        """返回每个AGV的局部观测（列表，每个元素是numpy数组）"""
        obs = []
        for i in range(self.n_agents):
            # 自身位置归一化到[0,1]
            pos = self.agents_pos[i]
            goal = self.goals_pos[i]
            # 相对目标方向
            rel_goal = (goal[0] - pos[0], goal[1] - pos[1])
            # 与其他AGV的相对位置
            rel_others = []
            for j in range(self.n_agents):
                if j != i:
                    other_pos = self.agents_pos[j]
                    rel_others.append(other_pos[0] - pos[0])
                    rel_others.append(other_pos[1] - pos[1])
            # 填充到10维（不足补0）
            obs_i = np.array([
                pos[0] / self.grid_size, pos[1] / self.grid_size,
                rel_goal[0] / self.grid_size, rel_goal[1] / self.grid_size,
                rel_others[0] / self.grid_size, rel_others[1] / self.grid_size,
                rel_others[2] / self.grid_size, rel_others[3] / self.grid_size,
                0.0, 0.0
            ], dtype=np.float32)
            obs.append(obs_i)
        return obs

    def _get_state(self):
        """返回全局状态（用于MADDPG critic），拼接所有智能体的观测"""
        obs = self._get_obs()
        return np.concatenate(obs, axis=0)