"""Install E05 patches, then enter verl-agent's Hydra entry point."""

import e05_adapter.apply_patches  # noqa: F401
from verl.trainer.main_ppo import main

if __name__ == "__main__":
    main()
