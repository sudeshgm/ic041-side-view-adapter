import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:  # shared CPU box: avoid thread oversubscription slowing the tiny test models
    import torch
    torch.set_num_threads(1)
except ImportError:
    pass
