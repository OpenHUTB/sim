"""Usage: python experiments/run_gail.py collect|train|evaluate --help"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from imitation.runner import main

if __name__ == "__main__":
    main()
