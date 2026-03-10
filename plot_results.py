# plot_results.py
import numpy as np
import matplotlib.pyplot as plt
import os

def smooth(data, window=50):
    """滑动平均"""
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        smoothed.append(np.mean(data[start:i+1]))
    return smoothed

def plot_results():
    maddpg_rewards = np.load('results/maddpg_rewards.npy')
    maddpg_success = np.load('results/maddpg_success.npy')
    ddpg_rewards = np.load('results/ddpg_rewards.npy')
    ddpg_success = np.load('results/ddpg_success.npy')
    iql_rewards = np.load('results/iql_rewards.npy')
    iql_success = np.load('results/iql_success.npy')

    episodes = np.arange(1, len(maddpg_rewards)+1)

    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    plt.plot(episodes, smooth(maddpg_rewards), label='MADDPG')
    plt.plot(episodes, smooth(ddpg_rewards), label='DDPG')
    plt.plot(episodes, smooth(iql_rewards), label='IQL')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Reward Comparison')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(episodes, smooth(maddpg_success), label='MADDPG')
    plt.plot(episodes, smooth(ddpg_success), label='DDPG')
    plt.plot(episodes, smooth(iql_success), label='IQL')
    plt.xlabel('Episode')
    plt.ylabel('Success Rate')
    plt.title('Success Rate Comparison')
    plt.legend()

    plt.tight_layout()
    plt.savefig('results/comparison.png')
    plt.show()

if __name__ == "__main__":
    plot_results()