# iql_agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import config
from networks import QNetwork
from utils import ReplayBuffer

device = config.DEVICE

class IQLAgent:
    def __init__(self, agent_id, obs_dim, action_dim):
        self.agent_id = agent_id
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = config.GAMMA
        self.tau = config.TAU
        self.batch_size = config.BATCH_SIZE
        self.epsilon = config.EPSILON_START
        self.epsilon_end = config.EPSILON_END
        self.epsilon_decay = config.EPSILON_DECAY
        self.steps = 0

        self.q_network = QNetwork(obs_dim, action_dim).to(device)
        self.target_network = QNetwork(obs_dim, action_dim).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config.CRITIC_LR)

        self.replay_buffer = ReplayBuffer(config.BUFFER_SIZE)

    def select_action(self, obs, explore=True):
        if explore and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = self.q_network(obs_tensor)
            action = torch.argmax(q_values, dim=-1).item()
        return action

    def store_transition(self, obs, action, reward, next_obs, done):
        self.replay_buffer.push(obs, action, reward, next_obs, done)

    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        batch = self.replay_buffer.sample(self.batch_size)
        obs_batch, action_batch, reward_batch, next_obs_batch, done_batch = batch

        obs_tensor = torch.FloatTensor(np.stack(obs_batch)).to(device)
        action_tensor = torch.LongTensor(np.stack(action_batch)).unsqueeze(1).to(device)
        reward_tensor = torch.FloatTensor(np.stack(reward_batch)).unsqueeze(1).to(device)
        next_obs_tensor = torch.FloatTensor(np.stack(next_obs_batch)).to(device)
        done_tensor = torch.FloatTensor(np.stack(done_batch)).unsqueeze(1).to(device)

        # 当前Q值
        current_q = self.q_network(obs_tensor).gather(1, action_tensor)

        # 目标Q值
        with torch.no_grad():
            max_next_q = self.target_network(next_obs_tensor).max(1, keepdim=True)[0]
            target_q = reward_tensor + self.gamma * (1 - done_tensor) * max_next_q

        loss = nn.MSELoss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 0.5)
        self.optimizer.step()

        # 更新epsilon
        self.steps += 1
        self.epsilon = max(self.epsilon_end, self.epsilon - (config.EPSILON_START - config.EPSILON_END)/self.epsilon_decay)

        # 软更新目标网络
        for target_param, param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

    def save_model(self, path):
        torch.save(self.q_network.state_dict(), f"{path}/iql_agent_{self.agent_id}_qnet.pth")