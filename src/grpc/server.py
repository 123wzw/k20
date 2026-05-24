#!/usr/bin/env python3
import sys
import os
import grpc
from concurrent import futures
import time
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mininet_sim'))

try:
    import network_pb2
    import network_pb2_grpc
except ImportError:
    print("Warning: Generated gRPC code not found. Run protos/generate_grpc_code.py first.")
    print("Using stub definitions for now...")
    class network_pb2:
        class Empty: pass
        class LinkState: pass
        class LinkStatesResponse: pass
        class SetLinkWeightRequest: pass
        class SetLinkWeightResponse: pass
        class AverageDelayResponse: pass
        class NetworkStatsResponse: pass
    class network_pb2_grpc:
        class NetworkMonitorServicer: pass

from topology import NetworkSimulator


class NetworkMonitorServicer(network_pb2_grpc.NetworkMonitorServicer):
    def __init__(self, simulator):
        self.simulator = simulator

    def GetLinkStates(self, request, context):
        try:
            link_states = self.simulator.get_link_states()
            response = network_pb2.LinkStatesResponse()
            response.success = True
            response.message = "Success"
            
            for state in link_states:
                link_state = network_pb2.LinkState()
                link_state.src = state['src']
                link_state.dst = state['dst']
                link_state.bandwidth = state['bandwidth']
                link_state.delay = state['delay']
                link_state.utilization = state['utilization']
                link_state.packet_loss = state['packet_loss']
                link_state.weight = state['weight']
                response.link_states.append(link_state)
            
            return response
        except Exception as e:
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return network_pb2.LinkStatesResponse(success=False, message=str(e))

    def SetLinkWeight(self, request, context):
        try:
            success = self.simulator.set_link_weight(request.src, request.dst, request.weight)
            if success:
                return network_pb2.SetLinkWeightResponse(
                    success=True, 
                    message=f"Link weight set to {request.weight} for {request.src}-{request.dst}"
                )
            else:
                return network_pb2.SetLinkWeightResponse(
                    success=False, 
                    message=f"Link {request.src}-{request.dst} not found"
                )
        except Exception as e:
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return network_pb2.SetLinkWeightResponse(success=False, message=str(e))

    def GetAverageDelay(self, request, context):
        try:
            avg_delay = self.simulator.get_average_delay()
            return network_pb2.AverageDelayResponse(
                average_delay=avg_delay,
                success=True,
                message="Success"
            )
        except Exception as e:
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return network_pb2.AverageDelayResponse(success=False, message=str(e))

    def GetNetworkStats(self, request, context):
        try:
            link_states = self.simulator.get_link_states()
            num_links = len(link_states)
            total_bandwidth = sum(s['bandwidth'] for s in link_states) if link_states else 0
            avg_utilization = sum(s['utilization'] for s in link_states) / num_links if num_links > 0 else 0
            
            response = network_pb2.NetworkStatsResponse(
                num_switches=self.simulator.config['network']['num_switches'],
                num_hosts=self.simulator.config['network']['num_hosts'],
                num_links=num_links,
                total_bandwidth=total_bandwidth,
                average_utilization=avg_utilization,
                success=True,
                message="Success"
            )
            
            for state in link_states:
                link_state = network_pb2.LinkState()
                link_state.src = state['src']
                link_state.dst = state['dst']
                link_state.bandwidth = state['bandwidth']
                link_state.delay = state['delay']
                link_state.utilization = state['utilization']
                link_state.packet_loss = state['packet_loss']
                link_state.weight = state['weight']
                response.link_states.append(link_state)
            
            return response
        except Exception as e:
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return network_pb2.NetworkStatsResponse(success=False, message=str(e))


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def serve():
    config = load_config(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'config', 'config.yaml'))
    
    simulator = NetworkSimulator(config)
    simulator.start_network()
    
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=config['grpc']['max_workers']))
    network_pb2_grpc.add_NetworkMonitorServicer_to_server(
        NetworkMonitorServicer(simulator), server
    )
    server.add_insecure_port(config['grpc']['server_address'])
    server.start()
    
    print(f"gRPC server started on {config['grpc']['server_address']}")
    print("Network simulator is running...")
    
    try:
        while True:
            time.sleep(86400)
    except KeyboardInterrupt:
        print("\nShutting down...")
        simulator.stop_network()
        server.stop(0)


if __name__ == '__main__':
    serve()
