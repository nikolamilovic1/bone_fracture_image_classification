from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import pandas as pd

class FolderBinaryDataset(Dataset):
    """Binary classification dataset that excludes blacklisted corrupted images"""
    def __init__(self, root, transform, blacklist_csv=None):
        self.transform = transform
        self.blacklist = set()
        
        # Load blacklist if provided
        if blacklist_csv and Path(blacklist_csv).exists():
            try:
                blacklist_df = pd.read_csv(blacklist_csv)
                # Convert relative paths to absolute paths
                # The blacklist contains paths relative to the dataset root
                dataset_root = Path(root).parent  # root is train/val/test, go up one level
                self.blacklist = set()
                for rel_path in blacklist_df['relative_path']:
                    abs_path = str(dataset_root / rel_path)
                    self.blacklist.add(abs_path)
                    # Also add resolved path in case of symlinks
                    try:
                        resolved_path = str(Path(abs_path).resolve())
                        self.blacklist.add(resolved_path)
                    except:
                        pass
                print(f"📋 Loaded blacklist with {len(blacklist_df)} corrupted images (expanded to {len(self.blacklist)} paths)")
            except Exception as e:
                print(f"⚠️ Warning: Could not load blacklist {blacklist_csv}: {e}")
        
        # Collect valid images
        self.items = []
        label_map = {"not fractured": 0, "fractured": 1}
        
        for sub, label in label_map.items():
            folder_path = Path(root) / sub
            if not folder_path.exists():
                continue
                
            for img_path in folder_path.rglob("*"):
                if img_path.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
                    img_path_str = str(img_path)
                    img_path_resolved = str(img_path.resolve())
                    
                    # Skip blacklisted images
                    if img_path_str in self.blacklist or img_path_resolved in self.blacklist:
                        print(f"🚫 Skipping blacklisted image: {img_path.name}")
                    else:
                        self.items.append((str(img_path), label))
        
        print(f"✅ Loaded {len(self.items)} valid images")
        
    def __len__(self): 
        return len(self.items)
        
    def __getitem__(self, i):
        path, label = self.items[i]
        # No try/except needed - corrupted images are pre-filtered!
        img = Image.open(path).convert("RGB")
        arr = np.array(img)
        x = self.transform(image=arr)["image"]
        return x, float(label)
