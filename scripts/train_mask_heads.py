"""Run the matched short16 continuation with only output mask heads trainable."""
from functools import lru_cache

import distillation_training_worker as worker
from training_policy import install_training_policy


@lru_cache(maxsize=None)
def heads_only(base):
    class HeadsOnly(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.requires_grad_(False)
            self.sep_model.band_masker.mask.requires_grad_(True)
    return HeadsOnly


def install_heads_policy(trainer):
    install_training_policy(trainer)
    original = trainer.get_model
    trainer.get_model = lambda name: heads_only(original(name))


if __name__ == '__main__':
    worker.install_training_policy = install_heads_policy
    worker.main()
