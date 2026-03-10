# ddpg_agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import config
from networks import Actor, DDPGCritic
from utils import ReplayBuffer

device = config.DEVICE

class DDPGAgent:
    def __init__(self, agent_id, obs_dim, action_dim):
        self.agent_id = agent_id
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = config.GAMMA
        self.tau = config.TAU
        self.batch_size = config.BATCH_SIZE

        self.actor = Actor(obs_dim, action_dim).to(device)
        self.target_actor = Actor(obs_dim, action_dim).to(device)
        self.critic = DDPGCritic(obs_dim, action_dim).to(device)
        self.target_critic = DDPGCritic(obs_dim, action_dim).to(device)

        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.ACTOR_LR)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config.CRITIC_LR)

        self.replay_buffer = ReplayBuffer(config.BUFFER_SIZE)

    def select_action(self, obs, explore=True):
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = self.actor(obs_tensor)
            if explore:
                probs = torch.softmax(logits, dim=-1).cpu().numpy().flatten()
                action = np.random.choice(self.action_dim, p=probs)
            else:
                action = torch.argmax(logits, dim=-1).item()
        return action

    def store_transition(self, obs, action, reward, next_obs, done):
        # 存储单个智能体的经验
        action_onehot = np.zeros(self.action_dim)
        action_onehot[action] = 1
        self.replay_buffer.push(obs, action_onehot, reward, next_obs, done)

    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        batch = self.replay_buffer.sample(self.batch_size)
        obs_batch, action_onehot_batch, reward_batch, next_obs_batch, done_batch = batch

        obs_tensor = torch.FloatTensor(np.stack(obs_batch)).to(device)
        action_onehot_tensor = torch.FloatTensor(np.stack(action_onehot_batch)).to(device)
        reward_tensor = torch.FloatTensor(np.stack(reward_batch)).unsqueeze(1).to(device)
        next_obs_tensor = torch.FloatTensor(np.stack(next_obs_batch)).to(device)
        done_tensor = torch.FloatTensor(np.stack(done_batch)).unsqueeze(1).to(device)

        # 目标Q值
        with torch.no_grad():
            next_logits = self.target_actor(next_obs_tensor)
            next_actions = torch.argmax(next_logits, dim=-1)
            next_onehot = torch.zeros(self.batch_size, self.action_dim).to(device)
            next_onehot.scatter_(1, next_actions.unsqueeze(1), 1)
            target_q = self.target_critic(next_obs_tensor, next_onehot)
            target_q = reward_tensor + self.gamma * (1 - done_tensor) * target_q

        # 当前Q值
        current_q = self.critic(obs_tensor, action_onehot_tensor)
        critic_loss = nn.MSELoss()(current_q, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optimizer.step()

        # Actor损失（使用确定性策略梯度，但离散动作下需处理）
        # 使用softmax概率加权
        probs = torch.softmax(self.actor(obs_tensor), dim=-1)
        q_values = []
        for a in range(self.action_dim):
            action_onehot_a = torch.zeros(self.batch_size, self.action_dim).to(device)
            action_onehot_a[:, a] = 1.0
            q_a = self.critic(obs_tensor, action_onehot_a)
            q_values.append(q_a)
        q_values = torch.stack(q_values, dim=2)  # (batch, 1, action_dim) 实际q_values每个是(batch,1)，cat后(batch,1,action_dim)
        # 重新调整
        q_values = torch.cat(q_values, dim=1)  # (batch, action_dim)
        expected_q = (probs * q_values).sum(dim=1).mean()
        actor_loss = -expected_q

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()

        # 软更新
        self._soft_update(self.target_actor, self.actor)
        self._soft_update(self.target_critic, self.critic)

    def _soft_update(self, target, source):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

    def save_model(self, path):
        torch.save(self.actor.state_dict(), f"{path}/ddpg_agent_{self.agent_id}_actor.pth")
        torch.save(self.critic.state_dict(), f"{path}/ddpg_agent_{self.agent_id}_critic.pth")