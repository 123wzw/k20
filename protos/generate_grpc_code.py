#!/usr/bin/env python3
import subprocess
import sys
import os

def generate_grpc_code():
    proto_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(os.path.dirname(proto_dir), 'src', 'grpc')
    
    os.makedirs(output_dir, exist_ok=True)
    
    proto_file = os.path.join(proto_dir, 'network.proto')
    
    cmd = [
        sys.executable, '-m', 'grpc_tools.protoc',
        f'-I{proto_dir}',
        f'--python_out={output_dir}',
        f'--grpc_python_out={output_dir}',
        proto_file
    ]
    
    print(f"Generating gRPC code from {proto_file}")
    print(f"Output directory: {output_dir}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        print("Successfully generated gRPC code!")
        print(f"Generated files:")
        for f in os.listdir(output_dir):
            if f.endswith('.py'):
                print(f"  - {f}")
    else:
        print(f"Error generating gRPC code: {result.stderr}")
        sys.exit(1)

if __name__ == '__main__':
    generate_grpc_code()
