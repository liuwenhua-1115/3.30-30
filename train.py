# train.py
import numpy as np
import torch
import os
from environment import AGVEnvironment
from maddpg import MADDPG
from ddpg_agent import DDPGAgent
from iql_agent import IQLAgent
import config

def train_maddpg(env, n_agents, obs_dim, action_dim, state_dim, episodes=config.EPISODES):
    maddpg = MADDPG(n_agents, obs_dim, action_dim, state_dim)
    episode_rewards = []
    success_rates = []
    success_window = 100  # 每100个episode计算成功率

    for episode in range(episodes):
        obs, state = env.reset()
        total_reward = np.zeros(n_agents)
        done = False
        step = 0

        while not done:
            actions = maddpg.select_action(obs, explore=True)
            next_obs, next_state, rewards, done, info = env.step(actions)
            maddpg.store_transition(obs, state, actions, rewards, next_obs, next_state, done)
            obs, state = next_obs, next_state
            total_reward += rewards
            step += 1

            if len(maddpg.replay_buffer) > config.BATCH_SIZE:
                maddpg.update()

        episode_rewards.append(total_reward.sum())
        # 计算成功率：所有智能体到达目标
        success = all(info['reached'])
        success_rates.append(success)

        if (episode+1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_success = np.mean(success_rates[-100:])
            print(f"MADDPG Episode {episode+1}: Avg Reward (last100) = {avg_reward:.2f}, Success Rate = {avg_success:.2f}")

    # 保存模型
    os.makedirs('models/maddpg', exist_ok=True)
    maddpg.save_models('models/maddpg')
    return episode_rewards, success_rates

def train_ddpg(env, n_agents, obs_dim, action_dim):
    agents = [DDPGAgent(i, obs_dim, action_dim) for i in range(n_agents)]
    episode_rewards = []
    success_rates = []

    for episode in range(config.EPISODES):
        obs, state = env.reset()
        total_reward = np.zeros(n_agents)
        done = False
        while not done:
            actions = []
            for i in range(n_agents):
                action = agents[i].select_action(obs[i], explore=True)
                actions.append(action)
            next_obs, next_state, rewards, done, info = env.step(actions)
            for i in range(n_agents):
                agents[i].store_transition(obs[i], actions[i], rewards[i], next_obs[i], done)
                if len(agents[i].replay_buffer) > config.BATCH_SIZE:
                    agents[i].update()
            obs = next_obs
            total_reward += rewards
        episode_rewards.append(total_reward.sum())
        success = all(info['reached'])
        success_rates.append(success)

        if (episode+1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_success = np.mean(success_rates[-100:])
            print(f"DDPG Episode {episode+1}: Avg Reward (last100) = {avg_reward:.2f}, Success Rate = {avg_success:.2f}")

    os.makedirs('models/ddpg', exist_ok=True)
    for i, agent in enumerate(agents):
        agent.save_model('models/ddpg')
    return episode_rewards, success_rates

def train_iql(env, n_agents, obs_dim, action_dim):
    agents = [IQLAgent(i, obs_dim, action_dim) for i in range(n_agents)]
    episode_rewards = []
    success_rates = []

    for episode in range(config.EPISODES):
        obs, state = env.reset()
        total_reward = np.zeros(n_agents)
        done = False
        while not done:
            actions = []
            for i in range(n_agents):
                action = agents[i].select_action(obs[i], explore=True)
                actions.append(action)
            next_obs, next_state, rewards, done, info = env.step(actions)
            for i in range(n_agents):
                agents[i].store_transition(obs[i], actions[i], rewards[i], next_obs[i], done)
                if len(agents[i].replay_buffer) > config.BATCH_SIZE:
                    agents[i].update()
            obs = next_obs
            total_reward += rewards
        episode_rewards.append(total_reward.sum())
        success = all(info['reached'])
        success_rates.append(success)

        if (episode+1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_success = np.mean(success_rates[-100:])
            print(f"IQL Episode {episode+1}: Avg Reward (last100) = {avg_reward:.2f}, Success Rate = {avg_success:.2f}")

    os.makedirs('models/iql', exist_ok=True)
    for i, agent in enumerate(agents):
        agent.save_model('models/iql')
    return episode_rewards, success_rates

if __name__ == "__main__":
    env = AGVEnvironment()
    n_agents = config.N_AGENTS
    obs_dim = config.OBS_DIM
    action_dim = config.ACTION_DIM
    state_dim = n_agents * obs_dim  # 全局状态是拼接所有观测

    print("Training MADDPG...")
    maddpg_rewards, maddpg_success = train_maddpg(env, n_agents, obs_dim, action_dim, state_dim)

    print("Training DDPG...")
    ddpg_rewards, ddpg_success = train_ddpg(env, n_agents, obs_dim, action_dim)

    print("Training IQL...")
    iql_rewards, iql_success = train_iql(env, n_agents, obs_dim, action_dim)

    # 保存训练数据
    np.save('results/maddpg_rewards.npy', maddpg_rewards)
    np.save('results/maddpg_success.npy', maddpg_success)
    np.save('results/ddpg_rewards.npy', ddpg_rewards)
    np.save('results/ddpg_success.npy', ddpg_success)
    np.save('results/iql_rewards.npy', iql_rewards)
    np.save('results/iql_success.npy', iql_success)

    print("Training finished. Results saved.")