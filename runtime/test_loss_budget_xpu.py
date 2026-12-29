"""One-node smoke harness for the actual trainer's loss budget and DCP resume."""

import os
from dataclasses import replace

from datasets import load_dataset
from torchtitan.hf_datasets.text_datasets import DATASETS
from torchtitan.trainer import Trainer
from xpu_torchtitan.titan_train import main


def load_smoke_subset(path):
    return load_dataset("parquet", data_files=path, split="train").shuffle(
        seed=int(os.environ["AGPT_DATA_SEED"])
    )


if __name__ == "__main__":
    DATASETS["prolong"] = replace(DATASETS["prolong"], loader=load_smoke_subset)
    if os.environ.get("AGPT_SMOKE_PAUSE") == "1":
        original = Trainer.should_continue_training

        def stop_after_first_checkpoint(self):
            return self.step < 1 and original(self)

        Trainer.should_continue_training = stop_after_first_checkpoint
    main()
