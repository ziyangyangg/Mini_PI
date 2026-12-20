#!/bin/bash
# Run the eight offline checks and the regression suite without training or opening a simulator.
set -eu
cd "$(dirname "$0")"
bash mini_pi.sh monitor_network.py --output-dir runs
bash mini_pi.sh -m unittest discover -s tests
echo "已完成。逐段实测值见 runs/dataflow_all.json。"
