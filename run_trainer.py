#!/usr/bin/env python3
"""
Wrapper to run trainer without TensorFlow warnings
"""
import os
# SET THESE BEFORE ANY OTHER IMPORTS
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress ALL TensorFlow messages
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['KMP_BLOCKTIME'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['KMP_AFFINITY'] = 'granularity=fine,compact,1,0'

# Now import other packages
import time
print("🚀 Running trainer with suppressed warnings...")
time.sleep(1)  # Give time for environment to settle

from trainer import run_training

if __name__ == "__main__":
    run_training()