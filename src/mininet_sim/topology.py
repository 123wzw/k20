#!/usr/bin/env python3
import random
import networkx as nx
from mininet.topo import Topo
from mininet.net import Mininet
from mininet.node import OVSSwitch, Controller, RemoteController
from mininet.link import TCLink
from mininet.cli import CLI
from mininet.log import setLogLevel, info
import time
import threading


class NetworkTopology(Topo):
    def __init__(self, num_switches=10, num_hosts=20, bandwidth_range=(10, 100), 
                 delay_range=(1, 10), **opts):
        super(NetworkTopology, self).__init__(**opts)
        self.num_switches = num_switches
        self.num_hosts = num_hosts
        self.bandwidth_range = bandwidth_range
        self.delay_range = delay_range
        self.link_properties = {}
        self.switches = []
        self.hosts = []
        self.build_topology()

    def build_topology(self):
        for i in range(self.num_switches):
            switch = self.addSwitch(f's{i+1}')
            self.switches.append(switch)

        self._create_mesh_connections()

        hosts_per_switch = self.num_hosts // self.num_switches
        remaining_hosts = self.num_hosts % self.num_switches
        host_idx = 0

        for i, switch in enumerate(self.switches):
            num_hosts_for_switch = hosts_per_switch + (1 if i < remaining_hosts else 0)
            for _ in range(num_hosts_for_switch):
                host = self.addHost(f'h{host_idx+1}')
                self.hosts.append(host)
                bw = random.uniform(*self.bandwidth_range)
                delay = f'{random.uniform(*self.delay_range):.2f}ms'
                self.addLink(host, switch, bw=bw, delay=delay)
                host_idx += 1

    def _create_mesh_connections(self):
        num_connections = 0
        for i in range(self.num_switches):
            for j in range(i + 1, self.num_switches):
                if random.random() < 0.5 or num_connections < self.num_switches:
                    bw = random.uniform(*self.bandwidth_range)
                    delay = random.uniform(*self.delay_range)
                    self.addLink(
                        self.switches[i], 
                        self.switches[j], 
                        bw=bw, 
                        delay=f'{delay:.2f}ms'
                    )
                    link_key = (self.switches[i], self.switches[j])
                    self.link_properties[link_key] = {
                        'bandwidth': bw,
                        'delay': delay,
                        'weight': 1
                    }
                    num_connections += 1


class NetworkSimulator:
    def __init__(self, config):
        self.config = config
        self.net = None
        self.topo = None
        self.link_stats = {}
        self.running = False
        self.monitor_thread = None

    def start_network(self):
        info('*** Creating network topology\n')
        self.topo = NetworkTopology(
            num_switches=self.config['network']['num_switches'],
            num_hosts=self.config['network']['num_hosts'],
            bandwidth_range=tuple(self.config['network']['link_bandwidth_range']),
            delay_range=tuple(self.config['network']['link_delay_range'])
        )

        info('*** Starting Mininet\n')
        self.net = Mininet(
            topo=self.topo,
            switch=OVSSwitch,
            controller=RemoteController,
            link=TCLink,
            autoSetMacs=True
        )
        
        self.net.start()
        self.running = True
        
        info('*** Starting network monitoring\n')
        self._initialize_link_stats()
        self._start_monitoring()
        
        info('*** Network is ready\n')
        return self.net

    def _initialize_link_stats(self):
        for (src, dst), props in self.topo.link_properties.items():
            self.link_stats[(src, dst)] = {
                'bandwidth': props['bandwidth'],
                'delay': props['delay'],
                'utilization': 0.0,
                'packet_loss': 0.0,
                'weight': props['weight']
            }

    def _start_monitoring(self):
        self.monitor_thread = threading.Thread(target=self._monitor_links, daemon=True)
        self.monitor_thread.start()

    def _monitor_links(self):
        while self.running:
            for (src, dst) in self.link_stats.keys():
                self.link_stats[(src, dst)]['utilization'] = random.uniform(0, 100)
                self.link_stats[(src, dst)]['packet_loss'] = random.uniform(0, 5)
                self.link_stats[(src, dst)]['delay'] = max(0.1, 
                    self.link_stats[(src, dst)]['delay'] + random.gauss(0, 0.5))
            time.sleep(1)

    def get_link_states(self):
        states = []
        for (src, dst), stats in self.link_stats.items():
            states.append({
                'src': src,
                'dst': dst,
                'bandwidth': stats['bandwidth'],
                'delay': stats['delay'],
                'utilization': stats['utilization'],
                'packet_loss': stats['packet_loss'],
                'weight': stats['weight']
            })
        return states

    def set_link_weight(self, src, dst, weight):
        key = (src, dst)
        if key in self.link_stats:
            self.link_stats[key]['weight'] = weight
            return True
        return False

    def get_average_delay(self):
        if not self.link_stats:
            return 0.0
        total_delay = sum(stats['delay'] for stats in self.link_stats.values())
        return total_delay / len(self.link_stats)

    def stop_network(self):
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2)
        if self.net:
            self.net.stop()
        info('*** Network stopped\n')

    def run_cli(self):
        CLI(self.net)


def create_test_topology():
    setLogLevel('info')
    config = {
        'network': {
            'num_switches': 10,
            'num_hosts': 20,
            'link_bandwidth_range': [10, 100],
            'link_delay_range': [1, 10]
        }
    }
    simulator = NetworkSimulator(config)
    simulator.start_network()
    simulator.run_cli()
    simulator.stop_network()


if __name__ == '__main__':
    create_test_topology()
