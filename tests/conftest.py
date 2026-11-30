import sys
from pathlib import Path

# Make the project root importable (hr_agent, agent_runner, ui).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
