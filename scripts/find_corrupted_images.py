#!/usr/bin/env python3
"""
Quick script to find corrupted images and create a blacklist.
This is a simplified version that doesn't require Jupyter.
"""

import sys
from pathlib import Path
import pandas as pd
from PIL import Image, ImageFile
from tqdm import tqdm

# Don't load truncated images - we want to catch them
ImageFile.LOAD_TRUNCATED_IMAGES = False

def find_corrupted_images(data_root):
    """Find all corrupted images in the dataset"""
    corrupted_images = []
    total_images = 0
    
    # Define valid image extensions
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    
    for split in ['train', 'val', 'test']:
        split_path = data_root / split
        if not split_path.exists():
            continue
            
        for class_name in ['fractured', 'not fractured']:
            class_path = split_path / class_name
            if not class_path.exists():
                continue
                
            # Get all image files
            image_files = [p for p in class_path.rglob("*") if p.suffix.lower() in valid_extensions]
            total_images += len(image_files)
            
            for img_path in tqdm(image_files, desc=f"Checking {split}/{class_name}"):
                try:
                    # Try to open and load the image
                    with Image.open(img_path) as img:
                        img.load()  # Force loading image data
                        img.convert('RGB')  # Test conversion
                        
                        # Check for suspicious file sizes
                        file_size = img_path.stat().st_size
                        if file_size < 100:  # Less than 100 bytes is suspicious
                            corrupted_images.append({
                                'relative_path': str(img_path.relative_to(data_root)),
                                'error': f'File too small: {file_size} bytes',
                                'split': split,
                                'class': class_name
                            })
                        
                except Exception as e:
                    # Image is corrupted
                    corrupted_images.append({
                        'relative_path': str(img_path.relative_to(data_root)),
                        'error': str(e),
                        'split': split,
                        'class': class_name
                    })
    
    return corrupted_images, total_images

def main():
    project_root = Path(__file__).parent.parent
    data_root = project_root / "data" / "Bone_Fracture_Binary_Classification" / "Bone_Fracture_Binary_Classification"
    
    if not data_root.exists():
        print(f"❌ Dataset not found at: {data_root}")
        return 1
    
    print(f"🔍 Scanning for corrupted images in: {data_root}")
    
    # Find corrupted images
    corrupted_images, total_images = find_corrupted_images(data_root)
    
    print(f"\n📊 Results:")
    print(f"Total images scanned: {total_images}")
    print(f"Corrupted images found: {len(corrupted_images)}")
    print(f"Success rate: {((total_images - len(corrupted_images)) / total_images * 100):.2f}%")
    
    # Save blacklist
    blacklist_file = project_root / "data" / "corrupted_images_blacklist.csv"
    
    if corrupted_images:
        corrupted_df = pd.DataFrame(corrupted_images)
        corrupted_df.to_csv(blacklist_file, index=False)
        
        print(f"\n🚨 Found corrupted images:")
        for img in corrupted_images:
            print(f"  - {img['relative_path']}: {img['error']}")
        
        print(f"\n💾 Blacklist saved to: {blacklist_file}")
        
        # Create removal script
        removal_script = project_root / "data" / "remove_corrupted_images.sh"
        with open(removal_script, 'w') as f:
            f.write("#!/bin/bash\\n")
            f.write("# Script to remove corrupted images\\n")
            f.write(f"echo 'Removing {len(corrupted_images)} corrupted images...'\\n")
            for img_info in corrupted_images:
                full_path = data_root / img_info['relative_path']
                f.write(f'rm "{full_path}"\\n')
            f.write("echo 'Done.'\\n")
        
        removal_script.chmod(0o755)
        print(f"🗑️  Removal script: {removal_script}")
        
    else:
        # Create empty blacklist
        pd.DataFrame(columns=['relative_path', 'error', 'split', 'class']).to_csv(blacklist_file, index=False)
        print(f"✅ No corrupted images found!")
        print(f"💾 Empty blacklist saved to: {blacklist_file}")
    
    print(f"\n🎯 Dataset is ready for training!")
    return 0

if __name__ == "__main__":
    exit(main())