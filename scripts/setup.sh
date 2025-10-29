#!/bin/bash
#
# This script sets up the project structure for the 
# "Conductor and Silos" architecture.
# It is idempotent, meaning it's safe to run multiple times.
#

set -e # Exit immediately if any command fails

echo "🏗️  Setting up project structure..."

# --- 1. Create all core directories ---
# The '-p' flag ensures 'mkdir' doesn't fail if the directory already exists.
echo "Ensuring core directories exist: src, configs, results, tmp, external_methods..."
mkdir -p src/adapters
mkdir -p configs
mkdir -p results
mkdir -p tmp
mkdir -p external_methods/eace_repo
mkdir -p external_methods/comte_repo
mkdir -p data # From your tree, but just in case
mkdir -p docs # From your tree

# --- 2. Handle the 'conductor' to 'src' migration ---
# This block handles moving your old 'conductor/adapters' into 'src/adapters'
if [ -d "conductor" ]; then
    echo "Found old 'conductor' directory, migrating adapters to 'src/adapters'..."
    
    # Safely move any files from the old adapters dir to the new one
    if [ -d "conductor/adapters" ]; then
        # Use 'mv -n' (no-clobber) or just copy and remove
        # Using 'cp -r' and 'rm -rf' is safer
        cp -r conductor/adapters/* src/adapters/
    fi
    
    # Remove the old 'conductor' directory
    rm -rf conductor
    echo "Migration complete. 'conductor' directory removed."
fi

# --- 3. Create all placeholder files ---
# 'touch' is idempotent. It will create the file if it doesn't exist,
# or simply update its timestamp if it does.
echo "Touching core files to ensure they exist..."

# Core 'src' files (The Conductor Logic)
touch src/main.py
touch src/data_loader.py
touch src/metrics.py
touch src/base_method.py

# Adapter files
touch src/adapters/__init__.py
touch src/adapters/eace_adapter.py
touch src/adapters/comte_adapter.py

# Config
touch configs/config.yaml

# Results & Analysis
touch results/analysis.ipynb
touch results/.gitkeep

# Tmp
touch tmp/.gitkeep

# Root requirements
touch requirements.txt

# External method stubs
touch external_methods/eace_repo/harness_eace.py
touch external_methods/eace_repo/requirements.txt
touch external_methods/comte_repo/harness_comte.py
touch external_methods/comte_repo/requirements.txt

# Data stubs (from your tree)
touch data/model.joblib
touch data/scaler.joblib
touch data/x_test.npy
touch data/x_train.npy
touch data/y_test.npy
touch data/y_train.npy

# --- 4. Final Report ---
echo -e "\n✅  Project structure is now set up."
echo "Here is the new file tree:"
tree