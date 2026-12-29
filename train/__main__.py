"""Train Mr. X from start to finish: python -m train. Run it again to carry on."""
import torch

from engine.cores import FAST_CPUS
from train import stages
from train.awake import stay_awake


def main():
    stay_awake()
    torch.manual_seed(1)
    torch.set_num_threads(max(1, len(FAST_CPUS) // 2))
    stages.log("Training started")
    try:
        stages.everything()
    except Exception as problem:
        stages.log(f"Stopped by an error: {problem!r}")
        raise


if __name__ == "__main__":
    main()
