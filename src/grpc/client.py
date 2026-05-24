#!/usr/bin/env python3
import sys
import os
import grpc
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import network_pb2
    import network_pb2_grpc
except ImportError:
    print("Warning: Generated gRPC code not found. Run protos/generate_grpc_code.py first.")
    print("Using stub client for testing...")
    class StubClient:
        def __init__(self, address):
            self.address = address
            self.link_states = [
                {'src': f's{i+1}', 'dst': f's{j+1}', 'bandwidth': 50.0, 
                 'delay': 5.0, 'utilization': 30.0, 'packet_loss': 0.5, 'weight': 1}
                for i in range(9) for j in range(i+1, 10)
            ][:45]
        def get_link_states(self): return self.link_states
        def set_link_weight(self, s, d, w): 
            for ls in self.link_states:
                if ls['src'] == s and ls['dst'] == d:
                    ls['weight'] = w
                    return True
            return False
        def get_average_delay(self): return 5.0
        def get_network_stats(self): 
            return {'num_switches': 10, 'num_hosts': 20, 'num_links': 45,
                    'total_bandwidth': 2250.0, 'average_utilization': 30.0,
                    'link_states': self.link_states}
    class NetworkClient(StubClient): pass
else:
    class NetworkClient:
        def __init__(self, server_address='localhost:50051'):
            self.channel = grpc.insecure_channel(server_address)
            self.stub = network_pb2_grpc.NetworkMonitorStub(self.channel)

        def get_link_states(self):
            response = self.stub.GetLinkStates(network_pb2.Empty())
            if response.success:
                return [
                    {
                        'src': ls.src,
                        'dst': ls.dst,
                        'bandwidth': ls.bandwidth,
                        'delay': ls.delay,
                        'utilization': ls.utilization,
                        'packet_loss': ls.packet_loss,
                        'weight': ls.weight
                    }
                    for ls in response.link_states
                ]
            else:
                raise Exception(f"Failed to get link states: {response.message}")

        def set_link_weight(self, src, dst, weight):
            request = network_pb2.SetLinkWeightRequest(src=src, dst=dst, weight=weight)
            response = self.stub.SetLinkWeight(request)
            return response.success

        def get_average_delay(self):
            response = self.stub.GetAverageDelay(network_pb2.Empty())
            if response.success:
                return response.average_delay
            else:
                raise Exception(f"Failed to get average delay: {response.message}")

        def get_network_stats(self):
            response = self.stub.GetNetworkStats(network_pb2.Empty())
            if response.success:
                return {
                    'num_switches': response.num_switches,
                    'num_hosts': response.num_hosts,
                    'num_links': response.num_links,
                    'total_bandwidth': response.total_bandwidth,
                    'average_utilization': response.average_utilization,
                    'link_states': [
                        {
                            'src': ls.src,
                            'dst': ls.dst,
                            'bandwidth': ls.bandwidth,
                            'delay': ls.delay,
                            'utilization': ls.utilization,
                            'packet_loss': ls.packet_loss,
                            'weight': ls.weight
                        }
                        for ls in response.link_states
                    ]
                }
            else:
                raise Exception(f"Failed to get network stats: {response.message}")

        def close(self):
            if hasattr(self, 'channel'):
                self.channel.close()


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def test_client():
    config = load_config(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'config', 'config.yaml'))
    client = NetworkClient(config['grpc']['server_address'])
    
    try:
        print("Testing GetLinkStates...")
        link_states = client.get_link_states()
        print(f"Got {len(link_states)} link states")
        for ls in link_states[:3]:
            print(f"  {ls['src']}-{ls['dst']}: delay={ls['delay']:.2f}ms, weight={ls['weight']}")
        
        print("\nTesting GetAverageDelay...")
        avg_delay = client.get_average_delay()
        print(f"Average delay: {avg_delay:.2f}ms")
        
        print("\nTesting GetNetworkStats...")
        stats = client.get_network_stats()
        print(f"Network: {stats['num_switches']} switches, {stats['num_hosts']} hosts, {stats['num_links']} links")
        
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()


if __name__ == '__main__':
    test_client()
