"""Project entry point for the upstream trainer with a fixed speaker encoder."""
from pathlib import Path
import importlib
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/wesep-real-tse'))
from training_policy import install_training_policy


def main():
    import fire
    trainer = importlib.import_module('wesep.bin.train')
    install_training_policy(trainer)
    fire.Fire(trainer.train)


if __name__ == '__main__':
    main()
