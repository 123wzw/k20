import sys
import os
import random
import time
import numpy as np
from collections import deque
from typing import List, Tuple, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class LinkFailureSimulator:
    def __init__(self, link_states: List[Dict], primary_links: Optional[List[Tuple[str, str]]] = None):
        self.link_states = link_states
        self.primary_links = primary_links or self._identify_primary_links()
        self.failed_links = set()
        self.link_history = {}
        
    def _identify_primary_links(self) -> List[Tuple[str, str]]:
        sorted_links = sorted(
            self.link_states,
            key=lambda x: x.get('bandwidth', 0),
            reverse=True
        )
        num_primary = max(3, len(sorted_links) // 3)
        return [(link['src'], link['dst']) for link in sorted_links[:num_primary]]
    
    def get_primary_links(self) -> List[Tuple[str, str]]:
        return list(self.primary_links)
    
    def fail_random_primary_link(self) -> Optional[Tuple[str, str]]:
        available_primary = [
            link for link in self.primary_links 
            if link not in self.failed_links
        ]
        if not available_primary:
            return None
        
        failed_link = random.choice(available_primary)
        self.failed_links.add(failed_link)
        self.link_history[failed_link] = {
            'failed_at': time.time(),
            'recovered_at': None,
            'recovery_time': None
        }
        return failed_link
    
    def fail_specific_link(self, src: str, dst: str) -> bool:
        link = (src, dst)
        if link in self.failed_links:
            return False
        self.failed_links.add(link)
        self.link_history[link] = {
            'failed_at': time.time(),
            'recovered_at': None,
            'recovery_time': None
        }
        return True
    
    def recover_link(self, src: str, dst: str) -> bool:
        link = (src, dst)
        if link not in self.failed_links:
            return False
        
        self.failed_links.remove(link)
        if link in self.link_history:
            self.link_history[link]['recovered_at'] = time.time()
            self.link_history[link]['recovery_time'] = (
                self.link_history[link]['recovered_at'] - 
                self.link_history[link]['failed_at']
            )
        return True
    
    def recover_all(self):
        for link in list(self.failed_links):
            self.recover_link(link[0], link[1])
    
    def is_link_failed(self, src: str, dst: str) -> bool:
        return (src, dst) in self.failed_links or (dst, src) in self.failed_links
    
    def get_failed_links(self) -> List[Tuple[str, str]]:
        return list(self.failed_links)
    
    def get_active_links(self, link_states: List[Dict]) -> List[Dict]:
        return [
            link for link in link_states
            if not self.is_link_failed(link['src'], link['dst'])
        ]
    
    def get_recovery_statistics(self) -> Dict:
        recovery_times = [
            info['recovery_time']
            for info in self.link_history.values()
            if info['recovery_time'] is not None
        ]
        return {
            'total_failures': len(self.link_history),
            'total_recoveries': len(recovery_times),
            'avg_recovery_time': np.mean(recovery_times) if recovery_times else 0,
            'min_recovery_time': min(recovery_times) if recovery_times else 0,
            'max_recovery_time': max(recovery_times) if recovery_times else 0,
            'currently_failed': len(self.failed_links)
        }


class NetworkConnectivityChecker:
    def __init__(self):
        import networkx as nx
        self.nx = nx
    
    def check_connectivity(self, link_states: List[Dict], failed_links: set) -> bool:
        G = self.nx.Graph()
        
        for link in link_states:
            src, dst = link['src'], link['dst']
            if (src, dst) not in failed_links and (dst, src) not in failed_links:
                G.add_edge(src, dst)
        
        if len(G.nodes()) == 0:
            return False
        
        return self.nx.is_connected(G)
    
    def get_number_of_components(self, link_states: List[Dict], failed_links: set) -> int:
        G = self.nx.Graph()
        
        for link in link_states:
            src, dst = link['src'], link['dst']
            if (src, dst) not in failed_links and (dst, src) not in failed_links:
                G.add_edge(src, dst)
        
        return self.nx.number_connected_components(G)


class FaultRecoveryTester:
    def __init__(self, config, router, agent):
        self.config = config
        self.router = router
        self.agent = agent
        
        self.failure_simulator = None
        self.connectivity_checker = NetworkConnectivityChecker()
        
        self.failure_events = []
        self.recovery_events = []
        self.recovery_times = deque(maxlen=100)
        self.successful_recoveries = 0
        self.total_failures = 0
        
        self.target_recovery_time = 1.0
        self.target_recovery_rate = 0.95
        
        self.baseline_delay = None
        self.current_delay = None
        
    def initialize(self, link_states: List[Dict]):
        self.failure_simulator = LinkFailureSimulator(link_states)
        self.baseline_delay = self.router.calculate_network_average_delay(link_states)
        
        print(f"Initialized fault recovery tester:")
        print(f"  Primary links identified: {len(self.failure_simulator.get_primary_links())}")
        print(f"  Baseline delay: {self.baseline_delay:.2f}ms")
        
    def inject_failure(self, link_states: List[Dict]) -> Tuple[Optional[Tuple[str, str]], List[Dict]]:
        failed_link = self.failure_simulator.fail_random_primary_link()
        if failed_link:
            self.total_failures += 1
            event = {
                'time': time.time(),
                'link': failed_link,
                'type': 'failure'
            }
            self.failure_events.append(event)
            print(f"  ⚠️  Link failure injected: {failed_link[0]}-{failed_link[1]}")
        
        active_links = self.failure_simulator.get_active_links(link_states)
        return failed_link, active_links
    
    def monitor_recovery(self, link_states: List[Dict], start_time: float) -> Dict:
        failed_links = self.failure_simulator.get_failed_links()
        is_connected = self.connectivity_checker.check_connectivity(
            link_states, set(failed_links)
        )
        
        current_delay = self.router.calculate_network_average_delay(link_states)
        
        if self.baseline_delay > 0:
            delay_ratio = current_delay / self.baseline_delay
        else:
            delay_ratio = 1.0
        
        recovery_metrics = {
            'is_connected': is_connected,
            'current_delay': current_delay,
            'delay_ratio': delay_ratio,
            'elapsed_time': time.time() - start_time,
            'num_failed_links': len(failed_links),
            'recovered': False
        }
        
        recovered = (
            is_connected and 
            delay_ratio < 1.5 and 
            recovery_metrics['elapsed_time'] <= self.target_recovery_time
        )
        
        if recovered and len(failed_links) > 0:
            self._record_recovery(start_time)
            for link in failed_links:
                self.failure_simulator.recover_link(link[0], link[1])
            recovery_metrics['recovered'] = True
        
        return recovery_metrics
    
    def _record_recovery(self, start_time: float):
        recovery_time = time.time() - start_time
        self.recovery_times.append(recovery_time)
        self.successful_recoveries += 1
        
        event = {
            'time': time.time(),
            'recovery_time': recovery_time,
            'type': 'recovery'
        }
        self.recovery_events.append(event)
    
    def get_statistics(self) -> Dict:
        recovery_rate = (
            self.successful_recoveries / self.total_failures 
            if self.total_failures > 0 else 0
        )
        avg_recovery_time = (
            np.mean(self.recovery_times) if self.recovery_times else 0
        )
        max_recovery_time = (
            max(self.recovery_times) if self.recovery_times else 0
        )
        
        meets_requirements = (
            recovery_rate >= self.target_recovery_rate and
            avg_recovery_time <= self.target_recovery_time
        )
        
        return {
            'total_failures': self.total_failures,
            'successful_recoveries': self.successful_recoveries,
            'recovery_rate': recovery_rate,
            'avg_recovery_time': avg_recovery_time,
            'max_recovery_time': max_recovery_time,
            'target_recovery_time': self.target_recovery_time,
            'target_recovery_rate': self.target_recovery_rate,
            'meets_requirements': meets_requirements
        }
    
    def print_statistics(self):
        stats = self.get_statistics()
        print("\n" + "=" * 60)
        print("故障恢复测试统计")
        print("=" * 60)
        print(f"总故障次数: {stats['total_failures']}")
        print(f"成功恢复次数: {stats['successful_recoveries']}")
        print(f"恢复率: {stats['recovery_rate'] * 100:.1f}%")
        print(f"平均恢复时间: {stats['avg_recovery_time'] * 1000:.1f}ms")
        print(f"最大恢复时间: {stats['max_recovery_time'] * 1000:.1f}ms")
        print(f"目标恢复率: {stats['target_recovery_rate'] * 100:.0f}%")
        print(f"目标恢复时间: {stats['target_recovery_time'] * 1000:.0f}ms")
        print(f"是否达标: {'✓ YES' if stats['meets_requirements'] else '✗ NO'}")
        print("=" * 60 + "\n")
    
    def reset(self):
        if self.failure_simulator:
            self.failure_simulator.recover_all()
        self.failure_events = []
        self.recovery_events = []
        self.recovery_times.clear()
        self.successful_recoveries = 0
        self.total_failures = 0


def test_fault_recovery():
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
    
    from ospf.router import OSPFRouter
    router = OSPFRouter(config, use_state_normalizer=True)
    router.initialize_graph(link_states)
    
    from dqn.agent import DQNAgent
    agent = DQNAgent(config)
    
    tester = FaultRecoveryTester(config, router, agent)
    tester.initialize(link_states)
    
    print("\nRunning fault recovery test...")
    for i in range(5):
        print(f"\nTest iteration {i+1}/5")
        
        failed_link, active_links = tester.inject_failure(link_states)
        
        if failed_link:
            start_time = time.time()
            recovered = False
            
            for step in range(10):
                recovery_metrics = tester.monitor_recovery(active_links, start_time)
                
                state = router.get_state_vector(active_links)
                action = agent.select_action(state, training=False)
                weight_changes = router.action_to_weight_changes(action, active_links)
                router.batch_update_weights(weight_changes)
                
                if recovery_metrics['recovered']:
                    recovered = True
                    print(f"  ✓ Recovered in {recovery_metrics['elapsed_time'] * 1000:.1f}ms")
                    break
                
                time.sleep(0.05)
            
            if not recovered:
                print(f"  ✗ Recovery failed or timed out")
    
    tester.print_statistics()


if __name__ == '__main__':
    test_fault_recovery()
