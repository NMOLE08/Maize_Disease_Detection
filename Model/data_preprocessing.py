import torch
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

class MaizeDiseaseDataset(Dataset):
    def __init__(self, root_dir, split='train', img_size=224):
        """
        Custom dataset for Maize Disease Classification
        
        Args:
            root_dir (str): Root directory of the dataset
            split (str): One of 'train', 'val', or 'test'
            img_size (int): Size to resize the images to (img_size x img_size)
        """
        self.root_dir = Path(root_dir) / 'splitted_data' / split
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        # Get all image paths and their corresponding labels
        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            for img_path in class_dir.glob('*.*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))
        
        # Define transformations
        self.transform = self._get_transforms(split, img_size)
    
    def _get_transforms(self, split, img_size):
        # Base transformations for all splits
        base_transforms = [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ]
        
        # Training data augmentation
        if split == 'train':
            train_transforms = [
                transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
                transforms.RandomRotation(15),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                *base_transforms
            ]
            return transforms.Compose(train_transforms)
        
        # Validation and test transformations (only basic preprocessing)
        return transforms.Compose(base_transforms)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
            
        return img, label

def get_data_loaders(batch_size=32, img_size=224, data_dir='.'):
    """
    Create and return data loaders for training, validation, and test sets
    
    Args:
        batch_size (int): Number of samples per batch
        img_size (int): Size to resize the images to (img_size x img_size)
        data_dir (str): Root directory containing the splitted_data folder
    
    Returns:
        dict: Dictionary containing train_loader, val_loader, and test_loader
    """
    # Create datasets
    train_dataset = MaizeDiseaseDataset(data_dir, 'train', img_size)
    val_dataset = MaizeDiseaseDataset(data_dir, 'val', img_size)
    test_dataset = MaizeDiseaseDataset(data_dir, 'test', img_size)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader,
        'class_names': train_dataset.classes
    }

def visualize_augmentations(dataset, num_images=5):
    """
    Visualize original and augmented images side by side
    """
    plt.figure(figsize=(15, 10))
    
    for i in range(num_images):
        # Get a random sample
        idx = np.random.randint(0, len(dataset))
        img, label = dataset[idx]
        
        # Convert tensor to numpy for visualization
        img = img.numpy().transpose((1, 2, 0))
        
        # Undo normalization for visualization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        # Plot
        plt.subplot(1, num_images, i+1)
        plt.imshow(img)
        plt.title(dataset.classes[label])
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Example usage
    data_dir = Path(__file__).parent
    
    # Get data loaders
    data_loaders = get_data_loaders(batch_size=32, img_size=224, data_dir=data_dir)
    
    # Print dataset statistics
    print(f"Number of classes: {len(data_loaders['class_names'])}")
    print(f"Class names: {data_loaders['class_names']}")
    print(f"Number of training batches: {len(data_loaders['train'])}")
    print(f"Number of validation batches: {len(data_loaders['val'])}")
    print(f"Number of test batches: {len(data_loaders['test'])}")
    
    # Visualize some augmented training images
    train_dataset = data_loaders['train'].dataset
    print("\nVisualizing augmented training images...")
    visualize_augmentations(train_dataset, num_images=5)
