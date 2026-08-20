from omegaconf import DictConfig
from .abide import load_abide_data
from .dataloader import init_dataloader, init_stratified_dataloader
from typing import List
import torch.utils as utils

def dataset_factory(cfg: DictConfig) -> List[utils.data.DataLoader]:
    assert cfg.dataset.name == 'abide'
    datasets = load_abide_data(cfg)
    dataloaders = init_stratified_dataloader(cfg, *datasets) \
        if cfg.dataset.stratified \
        else init_dataloader(cfg, *datasets)
    return dataloaders