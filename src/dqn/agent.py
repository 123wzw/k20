import sys
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import DQN, DuelingDQN
from replay_buffer import ReplayBuffer, PrioritizedReplayBuffer


class RewardNormalizer:
    def __init__(self, alpha=0.99):
        self.alpha = alpha
        self.mean = 0.0
        self.var = 1.0
        self.count = 0
        
    def update(self, reward):
        self.count += 1
        delta = reward - self.mean
        self.mean += delta / self.count
        delta2 = reward - self.mean
        self.var = self.alpha * self.var + (1 - self.alpha) * delta2 * delta2
        
    def normalize(self, reward):
        return reward / (np.sqrt(self.var) + 1e-8)


class DQNAgent:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.state_dim = config['dqn']['state_dim']
        self.action_dim = config['dqn']['action_dim']
        self.hidden_dim = config['dqn']['hidden_dim']
        self.learning_rate = config['dqn']['learning_rate']
        self.gamma = config['dqn']['gamma']
        self.epsilon = config['dqn']['epsilon_start']
        self.epsilon_end = config['dqn']['epsilon_end']
        self.epsilon_decay = config['dqn']['epsilon_decay']
        self.batch_size = config['dqn']['batch_size']
        self.target_update = config['dqn']['target_update']
        
        self.tau = config['dqn'].get('tau', 0.005)
        self.grad_clip = config['dqn'].get('grad_clip', 1.0)
        self.use_soft_update = config['dqn'].get('use_soft_update', True)
        self.learning_rate_decay = config['dqn'].get('lr_decay', 0.999)
        
        self.use_dueling = config['dqn'].get('use_dueling', False)
        self.use_double = config['dqn'].get('use_double', True)
        self.use_prioritized = config['dqn'].get('use_prioritized', False)
        self.use_reward_normalization = config['dqn'].get('use_reward_norm', True)
        
        if self.use_dueling:
            self.policy_net = DuelingDQN(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
            self.target_net = DuelingDQN(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
        else:
            self.policy_net = DQN(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
            self.target_net = DQN(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
        
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=self.learning_rate_decay)
        
        if self.use_prioritized:
            self.memory = PrioritizedReplayBuffer(config['dqn']['buffer_size'])
        else:
            self.memory = ReplayBuffer(config['dqn']['buffer_size'])
        
        self.training_step = 0
        self.beta = 0.4
        
        if self.use_reward_normalization:
            self.reward_normalizer = RewardNormalizer()
        
        self.loss_history = deque(maxlen=100)
        self.q_value_history = deque(maxlen=100)

    def select_action(self, state, training=True):
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_tensor)
                self.q_value_history.append(q_values.max().item())
                return q_values.argmax().item()

    def store_transition(self, state, action, reward, next_state, done):
        if self.use_reward_normalization:
            self.reward_normalizer.update(reward)
            reward = self.reward_normalizer.normalize(reward)
        self.memory.push(state, action, reward, next_state, done)

    def update_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def soft_update_target_network(self):
        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(
                self.tau * policy_param.data + (1.0 - self.tau) * target_param.data
            )

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return None
        
        if self.use_prioritized:
            states, actions, rewards, next_states, dones, indices, weights = self.memory.sample(
                self.batch_size, self.beta
            )
            weights = torch.FloatTensor(weights).to(self.device)
        else:
            states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        with torch.no_grad():
            if self.use_double:
                next_actions = self.policy_net(next_states).argmax(1, keepdim=True)
                next_q_values = self.target_net(next_states).gather(1, next_actions)
            else:
                next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)
            
            target_q_values = rewards.unsqueeze(1) + (
                self.gamma * next_q_values * (1 - dones.unsqueeze(1))
            )
        
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1))
        
        if self.use_prioritized:
            td_errors = torch.abs(current_q_values - target_q_values).squeeze()
            priorities = td_errors.detach().cpu().numpy() + 1e-6
            self.memory.update_priorities(indices, priorities)
            loss = (weights * td_errors.pow(2)).mean()
        else:
            criterion = nn.SmoothL1Loss()
            loss = criterion(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=self.grad_clip)
        self.optimizer.step()
        
        self.training_step += 1
        
        if self.use_soft_update:
            self.soft_update_target_network()
        else:
            if self.training_step % self.target_update == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())
        
        if self.training_step % 100 == 0:
            self.scheduler.step()
        
        loss_item = loss.item()
        self.loss_history.append(loss_item)
        
        return loss_item
    
    def get_avg_loss(self):
        return np.mean(self.loss_history) if self.loss_history else 0.0
    
    def get_avg_q_value(self):
        return np.mean(self.q_value_history) if self.q_value_history else 0.0

    def save_model(self, path, state_normalizer=None):
        save_dict = {
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step
        }
        
        if state_normalizer is not None:
            save_dict['state_normalizer_stats'] = state_normalizer.get_stats()
            
        if self.use_reward_normalization:
            save_dict['reward_normalizer'] = {
                'mean': self.reward_normalizer.mean,
                'var': self.reward_normalizer.var,
                'count': self.reward_normalizer.count
            }
            
        torch.save(save_dict, path)

    def load_model(self, path, state_normalizer=None):
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        
        if 'scheduler' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler'])
            
        self.epsilon = checkpoint.get('epsilon', self.epsilon)
        self.training_step = checkpoint.get('training_step', 0)
        
        if state_normalizer is not None and 'state_normalizer_stats' in checkpoint:
            state_normalizer.load_stats(checkpoint['state_normalizer_stats'])
            
        if self.use_reward_normalization and 'reward_normalizer' in checkpoint:
            rn_stats = checkpoint['reward_normalizer']
            self.reward_normalizer.mean = rn_stats['mean']
            self.reward_normalizer.var = rn_stats['var']
            self.reward_normalizer.count = rn_stats['count']
            
        print(f"Model loaded from {path}")

    def update_beta(self, episode_idx, num_episodes):
        if self.use_prioritized:
            self.beta = min(1.0, 0.4 + episode_idx * (1.0 - 0.4) / num_episodes)


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def test_agent():
    config = load_config(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 
        'config', 'config.yaml'
    ))
    
    agent = DQNAgent(config)
    print(f"Agent created with state_dim={agent.state_dim}, action_dim={agent.action_dim}")
    print(f"Device: {agent.device}")
    
    state = np.random.randn(agent.state_dim)
    action = agent.select_action(state)
    print(f"Selected action: {action}")
    
    for _ in range(100):
        next_state = np.random.randn(agent.state_dim)
        reward = np.random.randn()
        done = False
        agent.store_transition(state, action, reward, next_state, done)
        state = next_state
        action = agent.select_action(state)
    
    loss = agent.train_step()
    if loss:
        print(f"Training loss: {loss:.4f}")
    print("Agent test completed!")


if __name__ == '__main__':
    test_agent()
