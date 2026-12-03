import lightning as L
from torch.utils.data import DataLoader
from .dataset import FolderBinaryDataset
from .transforms import build_transforms
from hydra.utils import to_absolute_path
import os
from pathlib import Path
from ..models.timm_backbones import get_model_input_size

class XrayDataModule(L.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
    def setup(self, stage=None):
        # Get model-specific input size, fallback to config if needed
        if hasattr(self.cfg, 'model') and hasattr(self.cfg.model, 'name'):
            size = get_model_input_size(self.cfg.model.name)
            print(f"📏 Using model-specific input size: {size}x{size} for {self.cfg.model.name}")
        else:
            size = self.cfg.data.img_size
            print(f"📏 Using config input size: {size}x{size}")
        t_train, t_val = build_transforms(size)
        root = to_absolute_path(self.cfg.data.data_dir)
        
        if self.cfg.data.use_fake:
            import torch
            n = self.cfg.data.sample_limit or 128
            self.train = torch.utils.data.TensorDataset(
                torch.randn(n,3,size,size), torch.randint(0,2,(n,)).float()
            )
            self.val = torch.utils.data.TensorDataset(
                torch.randn(n//4,3,size,size), torch.randint(0,2,(n//4,)).float()
            )
            self.test = torch.utils.data.TensorDataset(
                torch.randn(n//8,3,size,size), torch.randint(0,2,(n//8,)).float()
            )
        else:
            # Check for corrupted images blacklist
            blacklist_csv = Path("data/corrupted_images_blacklist.csv")
            
            if blacklist_csv.exists():
                print("🚫 Using blacklist to exclude corrupted images")
                self.train = FolderBinaryDataset(os.path.join(root,"train"), t_train, blacklist_csv)
                self.val = FolderBinaryDataset(os.path.join(root,"val"), t_val, blacklist_csv)
                # Test set uses same transforms as validation
                test_path = os.path.join(root, "test")
                if os.path.exists(test_path):
                    self.test = FolderBinaryDataset(test_path, t_val, blacklist_csv)
                else:
                    self.test = None
            else:
                print("⚠️  No blacklist found - create one with: python scripts/find_corrupted_images.py")
                self.train = FolderBinaryDataset(os.path.join(root,"train"), t_train)
                self.val = FolderBinaryDataset(os.path.join(root,"val"), t_val)
                # Test set uses same transforms as validation
                test_path = os.path.join(root, "test")
                if os.path.exists(test_path):
                    self.test = FolderBinaryDataset(test_path, t_val)
                else:
                    self.test = None
    def train_dataloader(self):
        return DataLoader(self.train, batch_size=self.cfg.data.batch_size, shuffle=True,
                          num_workers=self.cfg.data.num_workers, pin_memory=True)
    def val_dataloader(self):
        return DataLoader(self.val, batch_size=self.cfg.data.batch_size, shuffle=False,
                          num_workers=self.cfg.data.num_workers, pin_memory=True)
    
    def test_dataloader(self):
        if hasattr(self, 'test') and self.test is not None:
            return DataLoader(self.test, batch_size=self.cfg.data.batch_size, shuffle=False,
                              num_workers=self.cfg.data.num_workers, pin_memory=True)
        return None
