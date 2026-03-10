# networks.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class Actor(nn.Module):
    """输入观测，输出离散动作的logits"""
    def __init__(self, obs_dim, action_dim, hidden_size=config.HIDDEN_SIZE):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_dim)

    def forward(self, obs):
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)
        return logits  # 未经过softmax，用于采样或argmax

class Critic(nn.Module):
    """输入状态（所有观测）和所有动作（one-hot），输出Q值"""
    def __init__(self, state_dim, action_dim, n_agents, hidden_size=config.HIDDEN_SIZE):
        super(Critic, self).__init__()
        # 动作的one-hot拼接：每个动作维度action_dim，共n_agents个
        self.action_dim = action_dim
        self.n_agents = n_agents
        total_action_dim = action_dim * n_agents
        self.fc1 = nn.Linear(state_dim + total_action_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)

    def forward(self, state, actions_onehot):
        # actions_onehot: (batch, n_agents * action_dim)
        x = torch.cat([state, actions_onehot], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q = self.fc3(x)
        return q

class DDPGCritic(nn.Module):
    """用于DDPG的Critic：输入单个观测+单个动作（one-hot）"""
    def __init__(self, obs_dim, action_dim, hidden_size=config.HIDDEN_SIZE):
        super(DDPGCritic, self).__init__()
        self.fc1 = nn.Linear(obs_dim + action_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)

    def forward(self, obs, action_onehot):
        x = torch.cat([obs, action_onehot], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q = self.fc3(x)
        return q

class QNetwork(nn.Module):
    """用于DQN，输入观测，输出每个动作的Q值"""
    def __init__(self, obs_dim, action_dim, hidden_size=config.HIDDEN_SIZE):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_dim)

    def forward(self, obs):
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        q_values = self.fc3(x)
        return q_values