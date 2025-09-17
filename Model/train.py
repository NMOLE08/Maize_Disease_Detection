import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import numpy as np
import time
import os
import copy
import matplotlib.pyplot as plt
from data_preprocessing import get_data_loaders

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    # Initialize lists to store training history
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []
    val_acc_history = []

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
                dataloader = dataloaders['train']
                dataset_sizes = len(dataloader.dataset)
            else:
                model.eval()   # Set model to evaluate mode
                dataloader = dataloaders['val']
                dataset_sizes = len(dataloader.dataset)

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data
            for inputs, labels in dataloader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # Zero the parameter gradients
                optimizer.zero_grad()

                # Forward pass
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # Backward pass + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # Statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes
            epoch_acc = running_corrects.double() / dataset_sizes
            
            # Store history
            if phase == 'train':
                train_loss_history.append(epoch_loss)
                train_acc_history.append(epoch_acc.item())
            else:
                val_loss_history.append(epoch_loss)
                val_acc_history.append(epoch_acc.item())

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # Deep copy the model if it's the best so far on validation set
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                # Save the best model
                torch.save(model.state_dict(), 'best_model.pth')

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:.4f}')

    # Load best model weights
    model.load_state_dict(best_model_wts)
    
    # Plot training history
    plot_training_history(train_loss_history, val_loss_history, train_acc_history, val_acc_history, num_epochs)
    
    return model, train_loss_history, val_loss_history, train_acc_history, val_acc_history

def plot_training_history(train_loss, val_loss, train_acc, val_acc, num_epochs):
    """Plot training and validation accuracy and loss"""
    plt.figure(figsize=(12, 4))
    
    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(range(1, num_epochs+1), train_loss, 'b-', label='Training Loss')
    plt.plot(range(1, num_epochs+1), val_loss, 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(range(1, num_epochs+1), train_acc, 'b-', label='Training Accuracy')
    plt.plot(range(1, num_epochs+1), val_acc, 'r-', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

def evaluate_model(model, test_loader, class_names):
    """Evaluate the model on test set and print classification report"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate accuracy
    correct = (np.array(all_preds) == np.array(all_labels)).sum()
    accuracy = correct / len(all_labels)
    print(f'Test Accuracy: {accuracy:.4f}')
    
    # Plot confusion matrix
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.show()

if __name__ == '__main__':
    # Set device to CPU
    device = torch.device("cpu")
    print(f"Using device: {device}")
    print("Note: Using CPU for training. This will be slower than GPU but will work reliably.")
    
    # Get data loaders with smaller batch size for CPU
    data_dir = os.path.dirname(os.path.abspath(__file__))
    batch_size = 16  # Reduced batch size for CPU
    print(f"Using batch size: {batch_size}")
    dataloaders = get_data_loaders(batch_size=batch_size, img_size=224, data_dir=data_dir)
    class_names = dataloaders['class_names']
    
    # Load pre-trained model (ResNet50)
    model_ft = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=True)
    
    # Freeze all layers
    for param in model_ft.parameters():
        param.requires_grad = False
    
    # Replace the last fully connected layer
    num_ftrs = model_ft.fc.in_features
    model_ft.fc = nn.Linear(num_ftrs, len(class_names))
    
    # Move model to device
    model_ft = model_ft.to(device)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    
    # Only parameters of the final layer are being optimized
    optimizer_ft = optim.Adam(model_ft.fc.parameters(), lr=0.001)
    
    # Decay LR by a factor of 0.1 every 7 epochs
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)
    
    # Train the model
    print("Starting training...")
    model_ft, train_loss, val_loss, train_acc, val_acc = train_model(
        model_ft, criterion, optimizer_ft, exp_lr_scheduler, num_epochs=20)
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    evaluate_model(model_ft, dataloaders['test'], class_names)
    
    print("Training complete!")
