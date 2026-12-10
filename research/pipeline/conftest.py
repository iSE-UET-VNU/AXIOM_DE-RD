import sys
from pathlib import Path

# Lets "pytest research/pipeline" import the research package from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
