import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# Import the datamodule to test
from src.data.celeba_datamodule import CelebADataModule

def visualize_batch(images, title, n_images=4):
    """Helper function to visualize a batch of images."""
    # Convert to numpy and move to CPU if needed
    images = images.detach().cpu().numpy()
    
    # Create a grid of images
    fig, axes = plt.subplots(1, min(n_images, len(images)), figsize=(15, 5))
    if not isinstance(axes, np.ndarray):
        axes = [axes]
    
    for idx, ax in enumerate(axes):
        img = images[idx]
        # Convert from (C, H, W) to (H, W, C) for matplotlib
        img = np.transpose(img, (1, 2, 0))
        # Normalize to [0, 1] range
        img = (img - img.min()) / (img.max() - img.min())
        
        ax.imshow(img)
        ax.axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def test_celeba_datamodule():
    """Test the CelebADataModule class."""
    print("Testing CelebADataModule...")
    
    # Initialize the datamodule
    data_dir = os.path.join(project_root, "data", "img_align_caleba", "img_align_celeba")
    datamodule = CelebADataModule(
        data_dir=data_dir,
        batch_size=4,
        num_workers=0,
        image_size=224,
        train_val_test_split=(0.8, 0.1, 0.1)
    )
    
    # Test prepare_data
    datamodule.prepare_data()
    print("prepare_data completed successfully!")
    
    # Test setup
    datamodule.setup()
    print("Setup completed successfully!")
    
    # Test train dataloader
    train_loader = datamodule.train_dataloader()
    train_batch = next(iter(train_loader))
    assert isinstance(train_batch, torch.Tensor)
    assert train_batch.shape == (4, 3, 224, 224)  # (batch_size, channels, height, width)
    print("Train dataloader tests passed!")
    
    # Visualize training batch
    print("\nVisualizing training batch...")
    visualize_batch(train_batch, "Training Batch")
    
    # Test validation dataloader
    val_loader = datamodule.val_dataloader()
    val_batch = next(iter(val_loader))
    assert isinstance(val_batch, torch.Tensor)
    assert val_batch.shape == (4, 3, 224, 224)
    print("Validation dataloader tests passed!")
    
    # Visualize validation batch
    print("\nVisualizing validation batch...")
    visualize_batch(val_batch, "Validation Batch")
    
    # Test test dataloader
    test_loader = datamodule.test_dataloader()
    test_batch = next(iter(test_loader))
    assert isinstance(test_batch, torch.Tensor)
    assert test_batch.shape == (4, 3, 224, 224)
    print("Test dataloader tests passed!")
    
    # Visualize test batch
    print("\nVisualizing test batch...")
    visualize_batch(test_batch, "Test Batch")
    
    # Test differentiability
    train_batch.requires_grad_(True)
    loss = train_batch.sum()
    loss.backward()
    assert train_batch.grad is not None
    assert not torch.allclose(train_batch.grad, torch.zeros_like(train_batch.grad))
    print("Differentiability tests passed!")
    
    # Test state_dict and load_state_dict
    state_dict = datamodule.state_dict()
    assert isinstance(state_dict, dict)
    datamodule.load_state_dict(state_dict)
    print("State dict tests passed!")
    
    print("CelebADataModule tests completed successfully!")

if __name__ == "__main__":
    test_celeba_datamodule()
