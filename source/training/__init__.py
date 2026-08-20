from .training import Train
from .contraining import ContraTrain
from .bc_training import BCAlterTrain
from omegaconf import DictConfig
from typing import List
import torch
import logging
import torch.utils.data as utils

def training_factory(cfg: DictConfig, model: torch.nn.Module,
                     optimizers: List[torch.optim.Optimizer],
                     dataloaders: List[utils.DataLoader],
                     logger: logging.Logger):
    train = cfg.model.get("train", None)
    if not train:
        train = cfg.training.name
    return eval(train)(cfg=cfg, model=model, optimizers=optimizers,
                       dataloaders=dataloaders, logger=logger)