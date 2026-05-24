import sys
import os
import networkx as nx
import numpy as np
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'grpc'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dqn')

from client import NetworkClient
from normalizer import StateNormalizer


class RewardShaper:
    def __init__(self, config):
        self.config = config
        self.baseline_delay = None
        self.best_delay = float('inf')
        self.reward_scale = 1.0
        
    def reset(self):
        self.baseline_delay = None
        self.best_delay = float('inf')
        
    def compute_reward(self, current_state, previous_state=None, action=None):
        reward = 0.0
        
        current_avg_delay = current_state['avg_delay']
        
        if previous_state is not None:
            prev_avg_delay = previous_state['avg_delay']
            
            delay_improvement = prev_avg_delay - current_avg_delay
            reward += delay_improvement * 5.0
            
            if current_avg_delay < prev_avg_delay:
                reward += 2.0
            elif current_avg_delay > prev_avg_delay:
                reward -= 1.0
        
        if current_avg_delay < self.best_delay:
            improvement = (self.best_delay - current_avg_delay) / max(self.best_delay, 1e-8)
            reward += improvement * 10.0
            self.best_delay = current_avg_delay
        
        if self.baseline_delay is None:
            self.baseline_delay = current_avg_delay
        
        if self.baseline_delay > 0:
            relative_improvement = (self.baseline_delay - current_avg_delay) / self.baseline_delay
            reward += relative_improvement * 3.0
        
        utilization_penalty = sum(current_state['avg_utilization']) / len(current_state['avg_utilization']) if current_state['avg_utilization'] else 0
        reward -= utilization_penalty * 0.01
        
        max_delay = max(current_state['delays']) if current_state['delays'] else 0
        if max_delay > 50:
            reward -= (max_delay - 50) * 0.1
        
        return reward * self.reward_scale


class OSPFRouter:
    def __init__(self, config, network_client=None, use_state_normalizer=True):
        self.config = config
        self.network_client = network_client
        self.graph = nx.Graph()
        self.link_weights = {}
        self.weight_min = config['ospf']['weight_min']
        self.weight_max = config['ospf']['weight_max']
        self.convergence_wait_time = config['ospf']['convergence_wait_time']
        
        self.use_state_normalizer = use_state_normalizer
        self.state_normalizer = StateNormalizer(
            state_dim=config['dqn']['state_dim'],
            use_standardization=True,
            use_clipping=True,
            clip_range=(-5, 5)
        )
        
        self.reward_shaper = RewardShaper(config)
        self.previous_state = None
        
    def initialize_graph(self, link_states):
        self.graph.clear()
        self.link_weights = {}
        
        for link in link_states:
            src = link['src']
            dst = link['dst']
            weight = link.get('weight', 1)
            self.graph.add_edge(src, dst, weight=weight, 
                                bandwidth=link['bandwidth'],
                                delay=link['delay'])
            self.link_weights[(src, dst)] = weight
            
    def update_link_weight(self, src, dst, new_weight):
        new_weight = int(max(self.weight_min, min(self.weight_max, new_weight)))
        
        if self.network_client:
            success = self.network_client.set_link_weight(src, dst, new_weight)
            if not success:
                return False
        
        if (src, dst) in self.link_weights:
            self.link_weights[(src, dst)] = new_weight
            self.graph[src][dst]['weight'] = new_weight
            return True
        return False
        
    def batch_update_weights(self, weight_changes):
        results = []
        for (src, dst), new_weight in weight_changes.items():
            success = self.update_link_weight(src, dst, new_weight)
            results.append(success)
        time.sleep(self.convergence_wait_time)
        return all(results)
        
    def compute_shortest_path(self, source, target):
        try:
            path = nx.shortest_path(self.graph, source=source, target=target, weight='weight')
            path_weight = nx.shortest_path_length(self.graph, source=source, target=target, weight='weight')
            return path, path_weight
        except nx.NetworkXNoPath:
            return None, float('inf')
            
    def compute_all_shortest_paths(self):
        paths = {}
        path_weights = {}
        nodes = list(self.graph.nodes())
        
        for i, source in enumerate(nodes):
            for target in nodes[i+1:]:
                path, weight = self.compute_shortest_path(source, target)
                if path:
                    paths[(source, target)] = path
                    path_weights[(source, target)] = weight
                    
        return paths, path_weights
        
    def calculate_network_average_delay(self, link_states):
        if not link_states:
            return 0.0
            
        total_delay = sum(link['delay'] for link in link_states)
        return total_delay / len(link_states)
        
    def calculate_path_delay(self, path):
        if not path or len(path) < 2:
            return 0.0
            
        total_delay = 0.0
        for i in range(len(path) - 1):
            src, dst = path[i], path[i+1]
            if self.graph.has_edge(src, dst):
                total_delay += self.graph[src][dst]['delay']
            elif self.graph.has_edge(dst, src):
                total_delay += self.graph[dst][src]['delay']
                
        return total_delay
        
    def get_state_vector(self, link_states, update_normalizer=False):
        if self.use_state_normalizer:
            raw_features = self.state_normalizer.normalize_raw_features(link_states)
            normalized_state = self.state_normalizer.normalize(
                raw_features, 
                update_stats=update_normalizer
            )
            return normalized_state
        else:
            features = []
            for link in link_states:
                features.extend([
                    link['delay'] / 100.0,
                    link['utilization'] / 100.0,
                    link['weight'] / self.weight_max
                ])
            
            state_dim = self.config['dqn']['state_dim']
            if len(features) < state_dim:
                features.extend([0.0] * (state_dim - len(features)))
            else:
                features = features[:state_dim]
            
            return np.array(features, dtype=np.float32)
    
    def get_state_info(self, link_states):
        return {
            'avg_delay': self.calculate_network_average_delay(link_states),
            'delays': [link['delay'] for link in link_states],
            'avg_utilization': [link['utilization'] for link in link_states],
            'weights': [link['weight'] for link in link_states]
        }
        
    def action_to_weight_changes(self, action, link_states, action_type='discrete'):
        weight_changes = {}
        
        if action_type == 'discrete':
            link_idx = action // 10
            weight_delta = (action % 10) - 5
            
            if link_idx < len(link_states):
                link = link_states[link_idx]
                src, dst = link['src'], link['dst']
                current_weight = link['weight']
                new_weight = current_weight + weight_delta
                new_weight = int(max(self.weight_min, min(self.weight_max, new_weight)))
                weight_changes[(src, dst)] = new_weight
                
        return weight_changes
        
    def calculate_reward(self, link_states, action=None):
        current_state_info = self.get_state_info(link_states)
        
        reward = self.reward_shaper.compute_reward(
            current_state_info,
            self.previous_state,
            action
        )
        
        self.previous_state = current_state_info
        return reward
        
    def calculate_reward_simple(self, current_avg_delay, previous_avg_delay=None):
        reward = -current_avg_delay
        
        if previous_avg_delay is not None:
            delay_improvement = previous_avg_delay - current_avg_delay
            reward += delay_improvement * 10
            
        return reward
        
    def reset_episode(self):
        self.reward_shaper.reset()
        self.previous_state = None
        
    def get_all_link_pairs(self, link_states):
        return [(link['src'], link['dst']) for link in link_states]


def test_ospf_router():
    import yaml
    
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        'config', 'config.yaml'
    )
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    link_states = [
        {'src': f's{i+1}', 'dst': f's{j+1}', 'bandwidth': 50.0, 
         'delay': 5.0 + i, 'utilization': 30.0, 'packet_loss': 0.5, 'weight': 1}
        for i in range(9) for j in range(i+1, 10)
    ][:45]
    
    router = OSPFRouter(config)
    router.initialize_graph(link_states)
    
    print(f"Graph has {len(router.graph.nodes())} nodes and {len(router.graph.edges())} edges")
    
    path, weight = router.compute_shortest_path('s1', 's10')
    print(f"Shortest path from s1 to s10: {path}, weight: {weight}")
    
    state = router.get_state_vector(link_states)
    print(f"State vector shape: {state.shape}")
    
    weight_changes = router.action_to_weight_changes(25, link_states)
    print(f"Weight changes from action 25: {weight_changes}")
    
    avg_delay = router.calculate_network_average_delay(link_states)
    reward = router.calculate_reward(avg_delay)
    print(f"Average delay: {avg_delay:.2f}, Reward: {reward:.2f}")
    
    print("OSPF Router test completed!")


if __name__ == '__main__':
    test_ospf_router()
