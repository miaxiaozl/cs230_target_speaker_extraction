"""Upstream trainer with fixed encoder and optional whole-utterance validation."""
from pathlib import Path
import importlib
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/wesep-real-tse'))
from training_policy import install_training_policy
from validation_policy import install_validation_policy
from frontend_policy import install_frontend_policy


def main():
    import fire
    trainer = importlib.import_module('wesep.bin.train')
    install_training_policy(trainer)
    install_frontend_policy(trainer)
    install_validation_policy(trainer)
    fire.Fire(trainer.train)


if __name__ == '__main__':
    main()
