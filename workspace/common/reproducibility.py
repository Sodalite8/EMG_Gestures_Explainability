import os
import random
import numpy as np
import torch


def set_seeds(seed: int = 0) -> None:
    random.seed(seed)
    
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Disable use_deterministic_algorithms due to AdaptiveAvgPool2d
    # which does not have a deterministic implementation in PyTorch
    # torch.use_deterministic_algorithms(True)
    
    print(f"Seeds is set to {seed}.")
    print("Use only deterministic algorithms in PyTorch.")


def set_seeds_on_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
