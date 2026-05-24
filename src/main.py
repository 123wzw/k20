#!/usr/bin/env python3
import sys
import os
import yaml
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dqn'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'grpc'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ospf'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fault_recovery'))

from agent import DQNAgent
from client import NetworkClient
from router import OSPFRouter
from scenario import FaultRecoveryTester


class TrafficOptimizer:
    def __init__(self, config_path, use_real_network=False, enable_fault_recovery=None):
        self.config = self.load_config(config_path)
        self.use_real_network = use_real_network
        
        self.network_client = None
        if use_real_network:
            self.network_client = NetworkClient(self.config['grpc']['server_address'])
        
        use_state_normalizer = self.config['ospf'].get('use_state_normalizer', True)
        self.agent = DQNAgent(self.config)
        self.router = OSPFRouter(self.config, self.network_client, use_state_normalizer=use_state_normalizer)
        
        self.reward_history = []
        self.delay_history = []
        self.loss_history = []
        self.q_value_history = []
        
        self.warmup_steps = self.config['training'].get('warmup_steps', 1000)
        self.total_steps = 0
        
        if enable_fault_recovery is None:
            enable_fault_recovery = self.config['training'].get('enable_fault_recovery', False)
        self.enable_fault_recovery = enable_fault_recovery
        
        self.fault_tester = None
        if self.enable_fault_recovery:
            self.fault_tester = FaultRecoveryTester(self.config, self.router, self.agent)
            self.fault_injection_interval = self.config['training'].get('fault_injection_interval', 20)
            self.max_recovery_attempts = self.config['training'].get('max_recovery_attempts', 20)
        
        self.in_fault_recovery = False
        self.failure_start_time = None
        self.recovery_attempts = 0
        
    def load_config(self, config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
            
    def get_link_states(self):
        if self.use_real_network and self.network_client:
            return self.network_client.get_link_states()
        else:
            return self._generate_simulated_link_states()
            
    def _generate_simulated_link_states(self):
        num_links = 45
        link_states = []
        for i in range(num_links):
            src_idx = i // 9
            dst_idx = i % 9 + 1
            if dst_idx <= src_idx:
                dst_idx += 1
            link_states.append({
                'src': f's{src_idx + 1}',
                'dst': f's{dst_idx + 1}',
                'bandwidth': np.random.uniform(10, 100),
                'delay': np.random.uniform(1, 10),
                'utilization': np.random.uniform(0, 100),
                'packet_loss': np.random.uniform(0, 5),
                'weight': np.random.randint(1, 100)
            })
        return link_states
        
    def train(self, num_episodes=None, max_steps=None):
        num_episodes = num_episodes or self.config['dqn']['num_episodes']
        max_steps = max_steps or self.config['dqn']['max_steps_per_episode']
        
        print(f"Starting training for {num_episodes} episodes...")
        print(f"Device: {self.agent.device}")
        print(f"Using real network: {self.use_real_network}")
        print(f"Warmup steps: {self.warmup_steps}")
        print(f"State normalization: {self.router.use_state_normalizer}")
        print(f"Fault recovery enabled: {self.enable_fault_recovery}")
        
        for episode in range(num_episodes):
            link_states = self.get_link_states()
            self.router.initialize_graph(link_states)
            self.router.reset_episode()
            
            if self.fault_tester:
                self.fault_tester.initialize(link_states)
            
            update_normalizer = (self.total_steps < self.warmup_steps)
            state = self.router.get_state_vector(link_states, update_normalizer=update_normalizer)
            
            episode_reward = 0
            episode_losses = []
            self.in_fault_recovery = False
            
            for step in range(max_steps):
                self.total_steps += 1
                
                if self.enable_fault_recovery and self.fault_tester and not self.in_fault_recovery:
                    if step > 0 and step % self.fault_injection_interval == 0:
                        print(f"\n  🔴 Episode {episode}, Step {step}: Injecting link failure...")
                        failed_link, active_links = self.fault_tester.inject_failure(link_states)
                        if failed_link:
                            self.in_fault_recovery = True
                            self.failure_start_time = time.time()
                            self.recovery_attempts = 0
                            link_states = active_links
                            update_normalizer = (self.total_steps < self.warmup_steps)
                            state = self.router.get_state_vector(link_states, update_normalizer=update_normalizer)
                
                if self.total_steps < self.warmup_steps:
                    action = np.random.randint(self.agent.action_dim)
                else:
                    action = self.agent.select_action(state, training=True)
                
                weight_changes = self.router.action_to_weight_changes(action, link_states)
                self.router.batch_update_weights(weight_changes)
                
                link_states = self.get_link_states()
                
                if self.in_fault_recovery and self.fault_tester:
                    self.recovery_attempts += 1
                    recovery_metrics = self.fault_tester.monitor_recovery(
                        link_states, self.failure_start_time
                    )
                    
                    if recovery_metrics['recovered']:
                        self.in_fault_recovery = False
                        recovery_time = recovery_metrics['elapsed_time'] * 1000
                        print(f"  🟢 Recovery successful in {recovery_time:.1f}ms "
                              f"(attempts: {self.recovery_attempts})")
                    elif self.recovery_attempts >= self.max_recovery_attempts:
                        self.in_fault_recovery = False
                        print(f"  🟡 Recovery timed out after {self.recovery_attempts} attempts")
                        self.fault_tester.failure_simulator.recover_all()
                
                update_normalizer = (self.total_steps < self.warmup_steps)
                next_state = self.router.get_state_vector(link_states, update_normalizer=update_normalizer)
                
                reward = self.router.calculate_reward(link_states, action)
                
                done = (step == max_steps - 1)
                
                self.agent.store_transition(state, action, reward, next_state, done)
                
                if self.total_steps >= self.warmup_steps:
                    loss = self.agent.train_step()
                else:
                    loss = None
                if loss is not None:
                    episode_losses.append(loss)
                
                state = next_state
                episode_reward += reward
            
            current_avg_delay = self.router.calculate_network_average_delay(link_states)
            
            if self.total_steps >= self.warmup_steps:
                self.agent.update_epsilon()
            self.agent.update_beta(episode, num_episodes)
            
            avg_loss = np.mean(episode_losses) if episode_losses else 0
            avg_q_value = self.agent.get_avg_q_value()
            self.reward_history.append(episode_reward)
            self.delay_history.append(current_avg_delay)
            self.loss_history.append(avg_loss)
            self.q_value_history.append(avg_q_value)
            
            if episode % self.config['training']['log_interval'] == 0:
                warmup_str = " (WARMUP)" if self.total_steps < self.warmup_steps else ""
                print(f"Episode {episode}/{num_episodes}{warmup_str} | "
                      f"Reward: {episode_reward:+.2f} | "
                      f"Avg Delay: {current_avg_delay:.2f}ms | "
                      f"Loss: {avg_loss:.4f} | "
                      f"Avg Q: {avg_q_value:.2f} | "
                      f"Epsilon: {self.agent.epsilon:.3f}")
                
                if self.fault_tester and self.fault_tester.total_failures > 0:
                    self.fault_tester.print_statistics()
                
            if episode % self.config['training']['save_interval'] == 0 and episode > 0:
                self.save_checkpoint(episode)
                
        self.save_results()
        if self.fault_tester and self.fault_tester.total_failures > 0:
            self.fault_tester.print_statistics()
        print("Training completed!")
        
    def save_checkpoint(self, episode):
        model_path = f"{self.config['training']['model_save_path']}_{episode}"
        state_normalizer = self.router.state_normalizer if self.router.use_state_normalizer else None
        self.agent.save_model(model_path, state_normalizer)
        print(f"Checkpoint saved to {model_path}")
        
    def save_results(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        reward_path = f"./logs/reward_log_{timestamp}.csv"
        with open(reward_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['episode', 'reward', 'avg_delay', 'loss', 'avg_q_value'])
            for i, (r, d, l, q) in enumerate(zip(self.reward_history, self.delay_history, self.loss_history, self.q_value_history)):
                writer.writerow([i, r, d, l, q])
        
        self.plot_results(timestamp)
        print(f"Results saved to ./logs/")
        
    def plot_results(self, timestamp):
        fig, axes = plt.subplots(4, 1, figsize=(12, 20))
        
        def smooth_curve(data, window=10):
            if len(data) < window:
                return data
            return np.convolve(data, np.ones(window)/window, mode='valid')
        
        axes[0].plot(self.reward_history, alpha=0.3, label='Raw')
        if len(self.reward_history) >= 10:
            axes[0].plot(smooth_curve(self.reward_history), label='Smoothed')
        axes[0].set_title('Episode Reward')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Reward')
        axes[0].legend()
        axes[0].grid(True)
        
        axes[1].plot(self.delay_history, alpha=0.3, label='Raw')
        if len(self.delay_history) >= 10:
            axes[1].plot(smooth_curve(self.delay_history), label='Smoothed')
        axes[1].set_title('Average Network Delay')
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Delay (ms)')
        axes[1].legend()
        axes[1].grid(True)
        
        axes[2].plot(self.loss_history, alpha=0.3, label='Raw')
        if len(self.loss_history) >= 10:
            axes[2].plot(smooth_curve(self.loss_history), label='Smoothed')
        axes[2].set_title('Training Loss')
        axes[2].set_xlabel('Episode')
        axes[2].set_ylabel('Loss')
        axes[2].legend()
        axes[2].grid(True)
        
        axes[3].plot(self.q_value_history, alpha=0.3, label='Raw')
        if len(self.q_value_history) >= 10:
            axes[3].plot(smooth_curve(self.q_value_history), label='Smoothed')
        axes[3].set_title('Average Q-Value')
        axes[3].set_xlabel('Episode')
        axes[3].set_ylabel('Q-Value')
        axes[3].legend()
        axes[3].grid(True)
        
        plt.tight_layout()
        plt.savefig(f"./results/training_results_{timestamp}.png")
        plt.close()
        
    def test(self, model_path=None):
        if model_path:
            state_normalizer = self.router.state_normalizer if self.router.use_state_normalizer else None
            self.agent.load_model(model_path, state_normalizer)
        
        link_states = self.get_link_states()
        self.router.initialize_graph(link_states)
        self.router.reset_episode()
        
        state = self.router.get_state_vector(link_states, update_normalizer=False)
        initial_avg_delay = self.router.calculate_network_average_delay(link_states)
        
        print(f"Initial average delay: {initial_avg_delay:.2f}ms")
        
        for step in range(10):
            action = self.agent.select_action(state, training=False)
            weight_changes = self.router.action_to_weight_changes(action, link_states)
            self.router.batch_update_weights(weight_changes)
            
            link_states = self.get_link_states()
            state = self.router.get_state_vector(link_states, update_normalizer=False)
            
            current_avg_delay = self.router.calculate_network_average_delay(link_states)
            print(f"Step {step+1}: Average delay = {current_avg_delay:.2f}ms")
            
            for (src, dst), weight in weight_changes.items():
                print(f"  Updated {src}-{dst} weight to {weight}")
        
        final_avg_delay = self.router.calculate_network_average_delay(link_states)
        improvement = ((initial_avg_delay - final_avg_delay) / initial_avg_delay) * 100
        
        print(f"\nFinal average delay: {final_avg_delay:.2f}ms")
        print(f"Delay improvement: {improvement:.2f}%")
        
    def run_fault_recovery_test(self, num_tests=20, model_path=None):
        if model_path:
            state_normalizer = self.router.state_normalizer if self.router.use_state_normalizer else None
            self.agent.load_model(model_path, state_normalizer)
        
        link_states = self.get_link_states()
        self.router.initialize_graph(link_states)
        self.router.reset_episode()
        
        if not self.fault_tester:
            self.fault_tester = FaultRecoveryTester(self.config, self.router, self.agent)
        
        self.fault_tester.initialize(link_states)
        
        print(f"\n{'='*60}")
        print(f"开始故障恢复测试 (共 {num_tests} 次)")
        print(f"{'='*60}")
        print(f"目标恢复时间: {self.config['fault_recovery']['target_recovery_time'] * 1000:.0f}ms")
        print(f"目标恢复率: {self.config['fault_recovery']['target_recovery_rate'] * 100:.0f}%")
        print(f"{'='*60}\n")
        
        for test_idx in range(num_tests):
            print(f"测试 [{test_idx + 1}/{num_tests}]", end=" ")
            
            link_states = self.get_link_states()
            failed_link, active_links = self.fault_tester.inject_failure(link_states)
            
            if failed_link:
                start_time = time.time()
                recovered = False
                
                for attempt in range(self.max_recovery_attempts):
                    state = self.router.get_state_vector(active_links, update_normalizer=False)
                    action = self.agent.select_action(state, training=False)
                    weight_changes = self.router.action_to_weight_changes(action, active_links)
                    self.router.batch_update_weights(weight_changes)
                    
                    recovery_metrics = self.fault_tester.monitor_recovery(active_links, start_time)
                    
                    if recovery_metrics['recovered']:
                        recovery_time = recovery_metrics['elapsed_time'] * 1000
                        print(f"✓ 恢复成功 ({recovery_time:.1f}ms)")
                        recovered = True
                        break
                
                if not recovered:
                    print(f"✗ 恢复超时 (链接: {failed_link[0]}-{failed_link[1]})")
                    self.fault_tester.failure_simulator.recover_all()
            else:
                print("- 跳过 (无可用主链路)")
            
            time.sleep(0.1)
        
        self.fault_tester.print_statistics()
        
        stats = self.fault_tester.get_statistics()
        return stats['meets_requirements']

    def close(self):
        if self.network_client:
            self.network_client.close()
        if self.fault_tester:
            self.fault_tester.reset()


def main():
    parser = argparse.ArgumentParser(description='SDN Traffic Optimization with DQN')
    parser.add_argument('--config', type=str, default='./config/config.yaml',
                        help='Path to configuration file')
    parser.add_argument('--mode', type=str, choices=['train', 'test', 'fault_test'], default='train',
                        help='Running mode: train, test, or fault_test')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to trained model for testing')
    parser.add_argument('--episodes', type=int, default=None,
                        help='Number of training episodes')
    parser.add_argument('--steps', type=int, default=None,
                        help='Max steps per episode')
    parser.add_argument('--use-network', action='store_true',
                        help='Use real Mininet network via gRPC')
    parser.add_argument('--enable-fault-recovery', action='store_true',
                        help='Enable fault recovery during training')
    parser.add_argument('--num-fault-tests', type=int, default=20,
                        help='Number of fault recovery tests')
    
    args = parser.parse_args()
    
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.config)
    
    enable_fault_recovery = args.enable_fault_recovery if args.enable_fault_recovery else None
    optimizer = TrafficOptimizer(
        config_path, 
        use_real_network=args.use_network,
        enable_fault_recovery=enable_fault_recovery
    )
    
    try:
        if args.mode == 'train':
            optimizer.train(num_episodes=args.episodes, max_steps=args.steps)
        elif args.mode == 'fault_test':
            success = optimizer.run_fault_recovery_test(
                num_tests=args.num_fault_tests,
                model_path=args.model
            )
            sys.exit(0 if success else 1)
        else:
            optimizer.test(model_path=args.model)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        optimizer.close()


if __name__ == '__main__':
    main()
