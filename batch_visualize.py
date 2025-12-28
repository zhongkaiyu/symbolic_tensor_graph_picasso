#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch visualize all CSV files in a directory.

Usage:
    python3 batch_visualize.py <directory> [output_dir] [format]

Examples:
    python3 batch_visualize.py sharding_spreadsheets/module3/tpsp_gpt
    python3 batch_visualize.py sharding_spreadsheets/module3/tpsp_gpt graphs png
"""
import sys
import os
import glob
from symbolic_tensor_graph.tensor import Tensor

def batch_visualize(directory, output_dir="visualizations", format="pdf"):
    """Batch visualize all CSV files in directory."""
    if not os.path.exists(directory):
        print(f"Error: Directory not found: {directory}")
        sys.exit(1)
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Input: {directory}")
    print(f"Output: {output_dir}")
    print(f"Format: {format}\n")
    
    csv_files = glob.glob(os.path.join(directory, "*.csv"))
    
    if not csv_files:
        print("No CSV files found")
        return
    
    print(f"Found {len(csv_files)} CSV files\n")
    
    success = 0
    failed = 0
    
    for i, csv_file in enumerate(csv_files, 1):
        basename = os.path.basename(csv_file).replace(".csv", "")
        output_path = os.path.join(output_dir, basename)
        
        print(f"[{i}/{len(csv_files)}] {basename}.csv")
        
        try:
            tensors = Tensor.parse_records(csv_file)
            Tensor.visualize(tensors, output_path, format=format)
            print(f"  Success ({len(tensors)} nodes) -> {basename}.{format}\n")
            success += 1
        except Exception as e:
            print(f"  Failed: {e}\n")
            failed += 1
    
    print("=" * 60)
    print(f"Done! Success: {success}, Failed: {failed}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)

def print_help():
    """Print help."""
    print("""
Batch Visualization Tool

Usage:
    python3 batch_visualize.py <directory> [output_dir] [format]

Arguments:
    directory  : Directory with CSV files (required)
    output_dir : Output directory (optional, default: visualizations)
    format     : Output format: pdf, png, svg, dot (default: pdf)

Examples:
    python3 batch_visualize.py sharding_spreadsheets/module3/tpsp_gpt
    python3 batch_visualize.py sharding_spreadsheets/module3/tpsp_gpt graphs
    python3 batch_visualize.py sharding_spreadsheets/module3/tpsp_gpt graphs png

Common directories:
    sharding_spreadsheets/module3/tpsp_gpt
    sharding_spreadsheets/module3/tp_gpt
    sharding_spreadsheets/module3/tpsp_moe

Note: Requires Graphviz (sudo apt-get install graphviz)
""")

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ["-h", "--help", "help"]:
        print_help()
        sys.exit(0)
    
    directory = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "visualizations"
    format = sys.argv[3] if len(sys.argv) > 3 else "pdf"
    
    valid_formats = ["pdf", "png", "svg", "dot"]
    if format not in valid_formats:
        print(f"Error: Invalid format '{format}'")
        print(f"Valid formats: {', '.join(valid_formats)}")
        sys.exit(1)
    
    batch_visualize(directory, output_dir, format)
