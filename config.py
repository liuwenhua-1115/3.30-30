# config.py
import torch  # 添加这一行

# 环境参数
GRID_SIZE = 30          # 网格大小 30x30
N_AGENTS = 3            # AGV数量
MAX_STEPS = 200         # 每个episode最大步数
OBSTACLE_RATIO = 0.1    # 障碍物比例（可选项，这里先不用）
USE_OBSTACLES = False   # 是否使用静态障碍物，为简化暂不使用

# 奖励参数
STEP_PENALTY = -0.1     # 每步惩罚
COLLISION_PENALTY = -1.0 # 碰撞惩罚
GOAL_REWARD = 10.0      # 到达目标奖励
GOAL_RADIUS = 1         # 到达目标的曼哈顿距离阈值

# 训练参数
EPISODES = 2000         # 总训练episode数
BATCH_SIZE = 128        # 批次大小
BUFFER_SIZE = 100000    # 经验回放缓冲区大小
GAMMA = 0.99            # 折扣因子
TAU = 0.01              # 目标网络软更新系数
ACTOR_LR = 1e-4         # Actor学习率
CRITIC_LR = 1e-3        # Critic学习率
EPSILON_START = 1.0     # 初始探索率（用于DQN）
EPSILON_END = 0.05      # 最小探索率
EPSILON_DECAY = 500     # 探索率衰减步数

# 网络参数
HIDDEN_SIZE = 256       # 隐藏层神经元数量
OBS_DIM = 10            # 每个AGV的观测维度（见环境说明）
ACTION_DIM = 5          # 离散动作数量（上、下、左、右、停止）

# 设备
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'