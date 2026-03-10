# maddpg.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import config
from networks import Actor, Critic
from utils import ReplayBuffer

device = config.DEVICE

class MADDPG:
    def __init__(self, n_agents, obs_dim, action_dim, state_dim):
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.gamma = config.GAMMA
        self.tau = config.TAU
        self.batch_size = config.BATCH_SIZE

        # 为每个智能体创建Actor和Critic网络
        self.actors = [Actor(obs_dim, action_dim).to(device) for _ in range(n_agents)]
        self.target_actors = [Actor(obs_dim, action_dim).to(device) for _ in range(n_agents)]
        self.critics = [Critic(state_dim, action_dim, n_agents).to(device) for _ in range(n_agents)]
        self.target_critics = [Critic(state_dim, action_dim, n_agents).to(device) for _ in range(n_agents)]

        # 初始化目标网络参数与主网络相同
        for i in range(n_agents):
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())
            self.target_critics[i].load_state_dict(self.critics[i].state_dict())

        # 创建优化器
        self.actor_optimizers = [optim.Adam(self.actors[i].parameters(), lr=config.ACTOR_LR) for i in range(n_agents)]
        self.critic_optimizers = [optim.Adam(self.critics[i].parameters(), lr=config.CRITIC_LR) for i in range(n_agents)]

        # 经验回放缓冲区（存储全局经验）
        self.replay_buffer = ReplayBuffer(config.BUFFER_SIZE)

        # 用于存储当前episode的transition
        self.obs = None
        self.state = None

    def select_action(self, obs, explore=True):
        """根据观测选择动作（每个智能体独立）
        obs: list of numpy arrays, each shape (obs_dim,)
        返回: list of ints (actions)
        """
        actions = []
        for i in range(self.n_agents):
            obs_tensor = torch.FloatTensor(obs[i]).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = self.actors[i](obs_tensor)  # (1, action_dim)
                if explore:
                    # 添加探索噪声：softmax采样
                    probs = torch.softmax(logits, dim=-1).cpu().numpy().flatten()
                    action = np.random.choice(self.action_dim, p=probs)
                else:
                    # 贪心
                    action = torch.argmax(logits, dim=-1).item()
            actions.append(action)
        return actions

    def store_transition(self, obs, state, actions, rewards, next_obs, next_state, done):
        """存储一条经验（全局）"""
        # 将动作转换为one-hot编码
        actions_onehot = []
        for a in actions:
            oh = np.zeros(self.action_dim)
            oh[a] = 1
            actions_onehot.append(oh)
        actions_onehot = np.concatenate(actions_onehot)  # (n_agents * action_dim)

        next_actions_onehot = None  # 这里不需要next动作的one-hot，因为MADDPG用target_actor计算next动作

        transition = (obs, state, actions_onehot, rewards, next_obs, next_state, done)
        self.replay_buffer.push(*transition)

    def update(self):
        """从缓冲区采样并更新所有智能体的网络"""
        if len(self.replay_buffer) < self.batch_size:
            return

        batch = self.replay_buffer.sample(self.batch_size)
        # 解包batch，每个元素是列表
        obs_batch, state_batch, actions_onehot_batch, rewards_batch, next_obs_batch, next_state_batch, done_batch = batch

        # 转换为张量
        obs_batch = [torch.FloatTensor(np.array(o)).to(device) for o in obs_batch]  # list of (batch, n_agents, obs_dim) ? 实际上obs_batch是list of n_agents arrays? 需要整理
        # 更好的处理：每个obs_batch是长度为n_agents的list，每个元素是(batch_size, obs_dim)
        # 我们需要重新组织数据：将obs_batch转换为 (n_agents, batch_size, obs_dim)
        n_agents = self.n_agents
        batch_size = self.batch_size
        obs_tensors = []
        for i in range(n_agents):
            obs_i = torch.FloatTensor(np.stack([o[i] for o in obs_batch])).to(device)  # (batch, obs_dim)
            obs_tensors.append(obs_i)
        # state_batch: (batch, state_dim)
        state_tensor = torch.FloatTensor(np.stack(state_batch)).to(device)
        # actions_onehot_batch: (batch, n_agents * action_dim)
        actions_onehot_tensor = torch.FloatTensor(np.stack(actions_onehot_batch)).to(device)
        # rewards_batch: list of (n_agents,) 转换为 (batch, n_agents)
        rewards_tensor = torch.FloatTensor(np.stack(rewards_batch)).to(device)
        # next_obs_batch: 同样处理
        next_obs_tensors = []
        for i in range(n_agents):
            next_obs_i = torch.FloatTensor(np.stack([no[i] for no in next_obs_batch])).to(device)
            next_obs_tensors.append(next_obs_i)
        next_state_tensor = torch.FloatTensor(np.stack(next_state_batch)).to(device)
        done_tensor = torch.FloatTensor(np.stack(done_batch)).unsqueeze(1).to(device)  # (batch,1)

        # 计算每个智能体的目标Q值
        # 首先用target_actors计算next动作的logits，再softmax采样得到next动作one-hot（实际取argmax？但为了连续性，使用概率加权？这里简化：使用argmax产生确定性策略）
        target_next_actions_onehot = []
        for i in range(n_agents):
            with torch.no_grad():
                next_logits = self.target_actors[i](next_obs_tensors[i])
                next_actions = torch.argmax(next_logits, dim=-1)  # (batch,)
                next_onehot = torch.zeros(batch_size, self.action_dim).to(device)
                next_onehot.scatter_(1, next_actions.unsqueeze(1), 1)
                target_next_actions_onehot.append(next_onehot)
        target_next_actions_onehot = torch.cat(target_next_actions_onehot, dim=-1)  # (batch, n_agents*action_dim)

        # 对于每个智能体，计算critic损失并更新
        for i in range(n_agents):
            # 当前Q值
            current_q = self.critics[i](state_tensor, actions_onehot_tensor).squeeze(1)  # (batch,)

            # 目标Q值
            with torch.no_grad():
                next_q = self.target_critics[i](next_state_tensor, target_next_actions_onehot).squeeze(1)  # (batch,)
                target_q = rewards_tensor[:, i] + self.gamma * (1 - done_tensor.squeeze()) * next_q

            # critic损失
            critic_loss = nn.MSELoss()(current_q, target_q)

            self.critic_optimizers[i].zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critics[i].parameters(), 0.5)
            self.critic_optimizers[i].step()

            # actor损失（使用当前策略的动作one-hot，但需要可微，我们使用softmax概率并取logits乘以critic梯度？标准MADDPG中actor损失是 -Q(s, a) 的均值，a由当前策略给出。
            # 为了可微，我们需要将动作表示为概率分布，然后通过Gumbel-Softmax采样或直接使用概率期望。这里简化：使用当前actor输出的logits，通过softmax得到概率，然后计算期望Q值作为actor损失（即 -E[Q(s, a)]）。
            # 但这样需要计算所有动作的Q值，对于离散动作，我们可以直接使用softmax概率乘以Q值（但Q值依赖于具体动作）。MADDPG原始论文对于离散动作采用了类似的方法：使用Gumbel-Softmax使得采样可微。
            # 为了简单，我们使用确定性策略梯度，但这里动作是离散的，所以可以使用softmax概率加权。
            # 实现方式：使用actor输出的logits经过softmax得到概率probs，然后计算所有动作的Q值（需要针对每个动作计算critic），再求期望。
            # 这样计算量稍大，但对于5个动作可行。
            probs = torch.softmax(self.actors[i](obs_tensors[i]), dim=-1)  # (batch, action_dim)
            # 对于每个动作，构造动作one-hot并计算Q值
            # 构造所有动作的one-hot，形状 (action_dim, batch, n_agents*action_dim)
            # 为简化，我们逐动作计算，然后加权求和
            q_values = []
            for a in range(self.action_dim):
                # 构造当前智能体动作a的one-hot，并与其他智能体的实际动作组合
                # 其他智能体的动作one-hot来自缓冲区（即实际执行的动作）
                # 注意：在actor更新时，我们应该使用其他智能体的实际动作（而不是策略输出），保持critic输入一致。
                # 将当前智能体的动作替换为a的one-hot
                actions_onehot_mod = actions_onehot_tensor.clone()  # (batch, n_agents*action_dim)
                # 计算当前智能体动作的起始索引
                start_idx = i * self.action_dim
                # 将对应位置置为a的one-hot
                actions_onehot_mod[:, start_idx:start_idx+self.action_dim] = 0
                actions_onehot_mod[:, start_idx + a] = 1.0
                # 计算该动作下的Q值
                q_a = self.critics[i](state_tensor, actions_onehot_mod).squeeze(1)  # (batch,)
                q_values.append(q_a)
            q_values = torch.stack(q_values, dim=1)  # (batch, action_dim)
            # 期望Q值
            expected_q = (probs * q_values).sum(dim=1).mean()  # 标量
            actor_loss = -expected_q

            self.actor_optimizers[i].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), 0.5)
            self.actor_optimizers[i].step()

        # 软更新目标网络
        for i in range(n_agents):
            self._soft_update(self.target_actors[i], self.actors[i])
            self._soft_update(self.target_critics[i], self.critics[i])

    def _soft_update(self, target, source):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

    def save_models(self, path):
        for i in range(self.n_agents):
            torch.save(self.actors[i].state_dict(), f"{path}/agent_{i}_actor.pth")
            torch.save(self.critics[i].state_dict(), f"{path}/agent_{i}_critic.pth")

    def load_models(self, path):
        for i in range(self.n_agents):
            self.actors[i].load_state_dict(torch.load(f"{path}/agent_{i}_actor.pth"))
            self.critics[i].load_state_dict(torch.load(f"{path}/agent_{i}_critic.pth"))
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())
            self.target_critics[i].load_state_dict(self.critics[i].state_dict())