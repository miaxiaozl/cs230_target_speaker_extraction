"""Project training policy: fixed pretrained speaker encoder, trainable separator."""
from functools import lru_cache


@lru_cache(maxsize=None)
def frozen_encoder_class(base_class):
    """Preserve state-dict keys while enforcing eval mode after every train()."""
    class FrozenEncoderModel(base_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.spk_ft.encoder.requires_grad_(False)
            self.spk_ft.encoder.eval()

        def train(self, mode=True):
            super().train(mode)
            self.spk_ft.encoder.eval()
            return self

    FrozenEncoderModel.__name__ = 'FrozenEncoder' + base_class.__name__
    return FrozenEncoderModel


def install_training_policy(trainer):
    """Apply the policy before DDP/optimizer construction in the original trainer."""
    original = trainer.get_model
    trainer.get_model = lambda name: frozen_encoder_class(original(name))
