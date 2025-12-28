#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualize computation graph from CSV file.

Usage:
    python3 visualize_graph.py <csv_file> [output_name] [format]

Examples:
    python3 visualize_graph.py sharding_spreadsheets/module3/tpsp_gpt/group_query_attention_kernel_2.csv
    python3 visualize_graph.py file.csv output_name png
"""
import sys
import os
from symbolic_tensor_graph.tensor import Tensor

def visualize_csv(csv_file, output_name=None, format="pdf"):
    """Visualize CSV computation graph."""
    if not os.path.exists(csv_file):
        print(f"Error: File not found: {csv_file}")
        sys.exit(1)
    
    if output_name is None:
        output_name = csv_file.replace(".csv", "_graph")
    
    print(f"Loading CSV: {csv_file}")
    
    try:
        tensors = Tensor.parse_records(csv_file)
        print(f"Loaded {len(tensors)} tensor nodes")
        
        input_nodes = sum(1 for t in tensors if t.op_type == "T")
        forward_nodes = sum(1 for t in tensors if not t.id.startswith('d'))
        backward_nodes = sum(1 for t in tensors if t.id.startswith('d'))
        
        print(f"  Input: {input_nodes}, Forward: {forward_nodes}, Backward: {backward_nodes}")
        
        print(f"\nGenerating {format}: {output_name}.{format}")
        Tensor.visualize(tensors, output_name, format=format)
        
        print(f"Done! Output: {output_name}.{format}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def print_help():
    """Print help."""
    print("""
Computation Graph Visualization Tool

Usage:
    python3 visualize_graph.py <csv_file> [output_name] [format]

Arguments:
    csv_file    : CSV file path (required)
    output_name : Output name without extension (optional)
    format      : Output format: pdf, png, svg, dot (default: pdf)

Examples:
    python3 visualize_graph.py sharding_spreadsheets/module3/tpsp_gpt/group_query_attention_kernel_2.csv
    python3 visualize_graph.py file.csv my_graph png
    python3 visualize_graph.py file.csv output svg

Common files:
    sharding_spreadsheets/module3/tpsp_gpt/group_query_attention_kernel_2.csv
    sharding_spreadsheets/module3/tp_gpt/group_query_attention_kernel.csv
    sharding_spreadsheets/module3/tpsp_gpt/llama_feed_forward_network.csv

Note: Requires Graphviz (sudo apt-get install graphviz)
""")

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ["-h", "--help", "help"]:
        print_help()
        sys.exit(0)
    
    csv_file = sys.argv[1]
    output_name = sys.argv[2] if len(sys.argv) > 2 else None
    format = sys.argv[3] if len(sys.argv) > 3 else "pdf"
    
    valid_formats = ["pdf", "png", "svg", "dot"]
    if format not in valid_formats:
        print(f"Error: Invalid format '{format}'")
        print(f"Valid formats: {', '.join(valid_formats)}")
        sys.exit(1)
    
    visualize_csv(csv_file, output_name, format)
