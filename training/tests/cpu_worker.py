"""Run the command line on CPU ranks; MMEngine otherwise selects one GPU for each rank."""

import torch

from cy_mmdet.cli import main

if __name__ == "__main__":
    torch.cuda.set_device = lambda _device: None
    main()
