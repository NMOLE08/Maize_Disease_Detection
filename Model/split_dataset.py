import os
import shutil
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

# Set random seed for reproducibility
random.seed(42)

# Define paths
base_dir = Path(__file__).parent / 'data'
output_dir = Path(__file__).parent / 'splitted_data'
class_dirs = ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy']

# Define split ratios
train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

# Ensure the ratios add up to 1
assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 0.0001, "Ratios must sum to 1"

# Create output directories
def create_directories():
    for split in ['train', 'val', 'test']:
        for class_name in class_dirs:
            os.makedirs(output_dir / split / class_name, exist_ok=True)

def split_dataset():
    total_images = 0
    for class_name in class_dirs:
        print(f"\nProcessing {class_name}...")
        
        # Get all image files for the current class
        class_path = base_dir / class_name
        if not class_path.exists():
            print(f"  Error: Directory not found: {class_path}")
            continue
            
        image_files = [f for f in class_path.glob('*') if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
        
        if not image_files:
            print(f"  No image files found in {class_path}")
            continue
            
        total_images += len(image_files)
        print(f"  Found {len(image_files)} images")
        
        # First split: train + temp (val + test)
        try:
            train_files, temp_files = train_test_split(
                image_files, 
                train_size=train_ratio,
                random_state=42,
                stratify=None  # No stratification for small classes
            )
            
            # Second split: val and test from temp
            if len(temp_files) > 1:  # Need at least 2 samples to split
                val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
                val_files, test_files = train_test_split(
                    temp_files,
                    train_size=val_ratio_adjusted,
                    random_state=42,
                    stratify=None
                )
            else:
                # If very few samples, just split them as best we can
                val_files = temp_files[:len(temp_files)//2]
                test_files = temp_files[len(temp_files)//2:]
                
        except Exception as e:
            print(f"  Error during split: {e}")
            # Fallback: split manually if scikit-learn fails
            n = len(image_files)
            train_files = image_files[:int(n * train_ratio)]
            val_files = image_files[int(n * train_ratio):int(n * (train_ratio + val_ratio))]
            test_files = image_files[int(n * (train_ratio + val_ratio)):]
        
        # Copy files to respective directories
        def copy_files(files, split):
            for file in files:
                dest = output_dir / split / class_name / file.name
                shutil.copy2(file, dest)
        
        copy_files(train_files, 'train')
        copy_files(val_files, 'val')
        copy_files(test_files, 'test')
        
        print(f"  Total images: {len(image_files)}")
        print(f"  Training: {len(train_files)} ({len(train_files)/len(image_files):.1%})")
        print(f"  Validation: {len(val_files)} ({len(val_files)/len(image_files):.1%})")
        print(f"  Testing: {len(test_files)} ({len(test_files)/len(image_files):.1%})")

if __name__ == "__main__":
    print("Starting dataset split...")
    print(f"Source directory: {base_dir}")
    print(f"Output directory: {output_dir}")
    
    if not base_dir.exists():
        print(f"Error: Source directory not found: {base_dir}")
        exit(1)
    
    try:
        create_directories()
        split_dataset()
        print("\nDataset split completed successfully!")
    except Exception as e:
        print(f"\nError during dataset split: {e}")
        print("Please make sure the input directory structure is correct and you have write permissions.")
