#!/bin/bash
# Migrate testingo from Python 3.9 to Python 3.12
set -e

PROJECT_DIR="/Users/apple/data_actions/BuildingApplicationsWithAIAgents"
NEW_PYTHON="3.12.11"

cd "$PROJECT_DIR"

echo "=== Step 1: Backup saved (testingo_pip_freeze_backup.txt) ==="

echo "=== Step 2: Remove testingo from .python-version (temporarily) ==="
# Use system or another version so we can delete testingo
pyenv local system 2>/dev/null || true

echo "=== Step 3: Delete old testingo virtualenv ==="
pyenv uninstall -f testingo 2>/dev/null || pyenv virtualenv-delete -f testingo 2>/dev/null || {
    echo "Note: testingo may be a system venv; trying alternative..."
    rm -rf ~/.pyenv/versions/testingo 2>/dev/null || true
}

echo "=== Step 4: Install Python $NEW_PYTHON (if needed) ==="
pyenv install -s "$NEW_PYTHON" 2>/dev/null || true

echo "=== Step 5: Create new testingo with Python $NEW_PYTHON ==="
pyenv virtualenv "$NEW_PYTHON" testingo

echo "=== Step 6: Set testingo as local env ==="
pyenv local testingo

echo "=== Step 7: Upgrade pip ==="
pip install --upgrade pip

echo "=== Step 8: Install project requirements ==="
pip install -r requirements.txt

echo "=== Step 9: Install key packages for this project ==="
pip install langchain langchain-openai langchain-ollama langchain-community langgraph \
    transformers datasets peft trl bitsandbytes accelerate

echo ""
echo "=== Migration complete! ==="
python --version
echo "To restore all 302 packages from backup: pip install -r testingo_pip_freeze_backup.txt"
echo "(Some packages may fail on Python 3.12; install project-specific ones as needed)"
