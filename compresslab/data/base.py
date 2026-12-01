import logging
import lightning as L
from typing import Dict, Any, Union, List
from torch.utils.data import DataLoader, Dataset
from compresslab.utils.config import DatasetsCfg, DataLoaderCfg
from compresslab.utils.registry import DataRegistry
from torchvision import transforms

class BaseDataset(Dataset):
    """A dataset base class that processes the transformations for images.
    
    Args:
        root (Union[str, List[str]]): Path to the dataset. When a list is provided, data is loaded from multiple directories.
        transform (Dict[str, Any], optional): The transformations to be applied to the data. `ToTensor()`
            is applied by default. Defaults to None.
    """
    def __init__(
        self,
        root: Union[str, List[str]],
        transform: Dict[str, Any] = None,
    ):
        self.root = root
        transform_list = []
        if transform is not None:
            for key, value in transform.items():
                if value is not None:
                    transform_list.append(getattr(transforms, key)(**value))
                else:
                    transform_list.append(getattr(transforms, key)())
        transform_list.append(transforms.ToTensor())    
        self.transform = transforms.Compose(transform_list)
            
        
class DataModule(L.LightningDataModule):
    def __init__(self, 
                 datasets: DatasetsCfg,
                 data_loader: DataLoaderCfg,
                 num_devices: int = 1,
                 test_only: bool = False):
        super().__init__()
        
        self.test_only = test_only
        self.data_loader = data_loader
        self.batch_size_per_device = max(1, data_loader.train.batch_size // max(1, num_devices))
        
        self.train_dataset = None
        self.val_dataset = None
        
        if datasets.train is None or datasets.val is None:
            if not self.test_only:
                logging.warning("Train or Val dataset is not provided. Automatically set to test only mode.")
            self.test_only = True
        elif not self.test_only:
            self.train_dataset = DataRegistry.get(datasets.train.key)(**datasets.train.params)
            self.val_dataset = DataRegistry.get(datasets.val.key)(**datasets.val.params)    
        
        self.test_dataset = [DataRegistry.get(t.key)(**t.params) for t in datasets.test]
    
    def train_dataloader(self):
        cfg = self.data_loader.train
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size_per_device,
            shuffle=cfg.shuffle,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
        )
    
    def val_dataloader(self):
        cfg = self.data_loader.val
        return DataLoader(
            self.val_dataset,
            batch_size=cfg.batch_size,
            shuffle=cfg.shuffle,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
        )
    
    def test_dataloader(self):
        cfg = self.data_loader.test
        loaders = [
            DataLoader(
                ds,
                batch_size=cfg.batch_size,
                shuffle=cfg.shuffle,
                num_workers=cfg.num_workers,
                pin_memory=cfg.pin_memory,
                persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
            )
            for ds in self.test_dataset
        ]
        return loaders[0] if len(loaders) == 1 else loaders