from typing import Literal

from pydantic import BaseModel
from lightning.fabric.plugins.precision.precision import _PRECISION_INPUT_STR, _PRECISION_INPUT_STR_ALIAS


class SSLConfig(BaseModel):
    wandb_project_name: str
    wandb_run_name: str
    wandb_host: str
    wandb_key: str

    pl_strategy: PL_STRATEGY
    pl_precision: _PRECISION_INPUT_STR | _PRECISION_INPUT_STR_ALIAS

    model: str
    ssl_type: str
    
    num_epochs: int
    lr: float
    trainset: str
    batch_size: int
    dataloader_num_worker: int

    input_size: int