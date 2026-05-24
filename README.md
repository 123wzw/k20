# SDN 智能路由优化系统 (DQN-OSPF)

基于深度强化学习 (DQN) 的软件定义网络 (SDN) 路由优化系统，通过动态调整 OSPF 链路权重来最小化全网平均延迟。

## 系统架构

```
┌─────────────────┐      gRPC       ┌─────────────────┐
│   DQN Agent     │ ◄──────────────► │  Mininet Network│
│   (智能体)      │                  │    Simulator    │
└────────┬────────┘                  └─────────────────┘
         │
         ▼
┌─────────────────┐
│  OSPF Router    │
│  (路由权重管理)  │
└─────────────────┘
```

## 项目结构

```
k20/
├── protos/                      # gRPC 协议定义
│   ├── network.proto           # 网络监控服务协议
│   └── generate_grpc_code.py   # gRPC 代码生成脚本
├── src/
│   ├── mininet_sim/            # Mininet 仿真模块
│   │   └── topology.py         # 网络拓扑定义与模拟器
│   ├── grpc/                   # gRPC 服务模块
│   │   ├── server.py           # gRPC 服务器
│   │   └── client.py           # gRPC 客户端
│   ├── dqn/                    # DQN 强化学习模块
│   │   ├── agent.py            # DQN 智能体
│   │   ├── model.py            # 神经网络模型
│   │   └── replay_buffer.py    # 经验回放缓冲区
│   ├── ospf/                   # OSPF 路由模块
│   │   └── router.py           # OSPF 路由权重管理
│   └── main.py                 # 主程序入口
├── config/
│   └── config.yaml             # 系统配置文件
├── logs/                       # 训练日志目录
├── results/                    # 训练结果目录
└── requirements.txt            # Python 依赖
```

## 功能特性

1. **网络仿真**：使用 Mininet 模拟包含 10 个交换机和 20 个主机的网络拓扑
2. **gRPC 接口**：提供网络状态监控和链路权重设置的远程调用接口
3. **DQN 智能体**：基于深度 Q 网络的强化学习智能体
4. **OSPF 路由优化**：动态调整链路权重以最小化网络延迟
5. **多种 DQN 变体**：支持 Double DQN、Dueling DQN、Prioritized Experience Replay

## 安装依赖

```bash
pip install -r requirements.txt
```

### 系统要求

- Ubuntu 20.04+ (Mininet 推荐环境)
- Python 3.8+
- Mininet 2.3.0+
- PyTorch 2.1.0+

### 安装 Mininet

```bash
sudo apt-get install mininet
```

## 快速开始

### 1. 生成 gRPC 代码

```bash
cd protos
python generate_grpc_code.py
```

### 2. 启动 Mininet 仿真和 gRPC 服务器

```bash
cd src/grpc
sudo python server.py
```

### 3. 训练 DQN 智能体

在另一个终端中运行：

```bash
cd src
python main.py --mode train --episodes 1000 --use-network
```

### 4. 测试训练好的模型

```bash
cd src
python main.py --mode test --model ./results/dqn_model.pth --use-network
```

## 使用方法

### 仅使用模拟网络训练（无需 Mininet）

如果没有 Mininet 环境，可以使用内置的网络模拟器进行训练：

```bash
cd src
python main.py --mode train --episodes 500
```

### 自定义配置

编辑 `config/config.yaml` 文件调整系统参数：

```yaml
network:
  num_switches: 10              # 交换机数量
  num_hosts: 20                 # 主机数量
  link_bandwidth_range: [10, 100]  # 带宽范围 (Mbps)
  link_delay_range: [1, 10]     # 延迟范围 (ms)

dqn:
  state_dim: 45                 # 状态向量维度
  action_dim: 45                # 动作空间维度
  hidden_dim: 256               # 隐藏层维度
  learning_rate: 0.0001         # 学习率
  gamma: 0.99                   # 折扣因子
  epsilon_start: 1.0            # 初始探索率
  epsilon_end: 0.01             # 最小探索率
  buffer_size: 10000            # 经验回放缓冲区大小
  batch_size: 64                # 批次大小
```

## gRPC API 说明

### GetLinkStates - 获取链路状态

获取所有网络链路的当前状态信息。

**请求**：`Empty`

**响应**：
```protobuf
message LinkStatesResponse {
    repeated LinkState link_states = 1;
    bool success = 2;
    string message = 3;
}
```

### SetLinkWeight - 设置链路权重

设置指定链路的 OSPF 权重。

**请求**：
```protobuf
message SetLinkWeightRequest {
    string src = 1;
    string dst = 2;
    int32 weight = 3;
}
```

**响应**：
```protobuf
message SetLinkWeightResponse {
    bool success = 1;
    string message = 2;
}
```

### GetAverageDelay - 获取平均延迟

获取全网平均延迟。

**请求**：`Empty`

**响应**：
```protobuf
message AverageDelayResponse {
    float average_delay = 1;
    bool success = 2;
    string message = 3;
}
```

## DQN 算法说明

### 状态表示 (State)

状态向量包含每条链路的三个特征：
- 归一化延迟 (delay / 100)
- 归一化利用率 (utilization / 100)
- 归一化权重 (weight / max_weight)

### 动作表示 (Action)

动作空间是离散的，每个动作表示：
- 选择哪条链路 (link_idx = action // 10)
- 权重调整量 (delta = (action % 10) - 5)

### 奖励函数 (Reward)

```
reward = -current_avg_delay + 10 * (previous_avg_delay - current_avg_delay)
```

奖励由两部分组成：
1. 当前平均延迟的负值（目标是最小化延迟）
2. 延迟改进的额外奖励（激励延迟降低）

### 网络结构

```
Input (45)
   │
   ▼
Linear(45→256) + LayerNorm + ReLU
   │
   ▼
Linear(256→256) + LayerNorm + ReLU
   │
   ▼
Linear(256→128) + LayerNorm + ReLU
   │
   ▼
Linear(128→45) → Q-values
```

## 运行示例

### 训练输出示例

```
Starting training for 1000 episodes...
Device: cpu
Using real network: False
Episode 0/1000 | Reward: -500.25 | Avg Delay: 5.23ms | Loss: 0.0000 | Epsilon: 0.995
Episode 10/1000 | Reward: -450.12 | Avg Delay: 4.89ms | Loss: 0.0234 | Epsilon: 0.946
Episode 20/1000 | Reward: -420.56 | Avg Delay: 4.52ms | Loss: 0.0189 | Epsilon: 0.899
...
```

### 测试输出示例

```
Initial average delay: 5.67ms
Step 1: Average delay = 5.43ms
  Updated s1-s3 weight to 15
Step 2: Average delay = 5.21ms
  Updated s2-s5 weight to 8
...
Final average delay: 4.32ms
Delay improvement: 23.81%
```

## 结果可视化

训练完成后，系统会自动生成以下文件：
- `./logs/reward_log_*.csv` - 训练数据 CSV 文件
- `./results/training_results_*.png` - 训练曲线图（奖励、延迟、损失）

## 模块说明

### NetworkSimulator ([topology.py](file:///d:/桌面/biaozhu/abiaozhu/k20/src/mininet_sim/topology.py))

Mininet 网络模拟器，负责：
- 创建包含 10 个交换机和 20 个主机的网络拓扑
- 实时监控链路状态（带宽、延迟、利用率、丢包率）
- 支持链路权重的动态调整

### DQNAgent ([agent.py](file:///d:/桌面/biaozhu/abiaozhu/k20/src/dqn/agent.py))

深度 Q 网络智能体，负责：
- 根据网络状态选择动作
- 存储和采样经验回放
- 训练神经网络更新 Q 值
- 支持 Double DQN 和 Prioritized Replay

### OSPFRouter ([router.py](file:///d:/桌面/biaozhu/abiaozhu/k20/src/ospf/router.py))

OSPF 路由管理模块，负责：
- 维护网络拓扑图
- 计算最短路径
- 将 DQN 动作转换为链路权重调整
- 计算奖励函数

## 注意事项

1. **Mininet 需要 root 权限**：运行 `server.py` 时需要使用 `sudo`
2. **gRPC 端口冲突**：确保端口 50051 未被占用
3. **训练时间**：1000 个 episode 大约需要 30-60 分钟（取决于硬件）
4. **CUDA 支持**：如果有 NVIDIA GPU，PyTorch 会自动使用 GPU 加速

## 扩展功能

可以进一步扩展的功能：
- 实现 Noisy DQN 和 Rainbow DQN
- 添加更多网络状态特征（流量矩阵、拥塞程度）
- 支持连续动作空间 (DDPG, PPO)
- 实现多智能体分布式优化
- 添加真实流量生成器

## 许可证

本项目仅供学习和研究使用。
