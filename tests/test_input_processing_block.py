import os
import sys
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# Import the components to test
from src.models.components.Input_processing_block import JPGFolderDataset, PatchEmbedWithPosition

def visualize_image(tensor, title):
    """Helper function to visualize a tensor as an image."""
    # Convert to numpy and move to CPU if needed
    img = tensor.detach().cpu().numpy()
    
    # If batch dimension exists, take first image
    if len(img.shape) == 4:
        img = img[0]
    
    # Convert from (C, H, W) to (H, W, C) for matplotlib
    img = np.transpose(img, (1, 2, 0))
    
    # Normalize to [0, 1] range
    img = (img - img.min()) / (img.max() - img.min())
    
    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    plt.show()

def test_jpg_folder_dataset():
    """Test the JPGFolderDataset class with actual CelebA images."""
    print("Testing JPGFolderDataset with CelebA images...")
    
    # Use the actual CelebA dataset directory
    celeba_dir = os.path.join(project_root, "data", "img_align_caleba", "img_align_celeba")
    
    # Test dataset initialization
    dataset = JPGFolderDataset(celeba_dir)
    assert len(dataset) > 0, "Dataset should contain images"
    print(f"Found {len(dataset)} images in CelebA dataset")
    
    # Test dataset item retrieval
    for i in range(min(5, len(dataset))):  # Test first 5 images or less if dataset is smaller
        img = dataset[i]
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"
        print(f"Successfully loaded image {i}")
    print("Image loading tests passed!")
    
    # Test with transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    
    dataset = JPGFolderDataset(celeba_dir, transform=transform)
    img = dataset[0]
    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, 224, 224)
    print("Transform tests passed!")
    
    # Visualize input image
    print("\nVisualizing first CelebA image...")
    visualize_image(img, "CelebA Input Image")
    
    print("JPGFolderDataset tests completed successfully!")

def test_patch_embed_with_position():
    """Test the PatchEmbedWithPosition module."""
    print("\nTesting PatchEmbedWithPosition...")
    
    # Test initialization
    in_channels = 3
    img_size = 32
    patch_size = 8
    dim_interface = 64
    
    model = PatchEmbedWithPosition(
        in_channels=in_channels,
        img_size=img_size,
        patch_size=patch_size,
        dim_interface=dim_interface
    )
    
    # Test components
    assert isinstance(model.proj, torch.nn.Conv2d)
    assert isinstance(model.pos_embed, torch.nn.Parameter)
    assert isinstance(model.norm, torch.nn.LayerNorm)
    print("Component initialization tests passed!")
    
    # Test forward pass shape
    batch_size = 4
    x = torch.randn(batch_size, in_channels, img_size, img_size)
    out = model(x)
    
    num_patches = (img_size // patch_size) ** 2
    assert out.shape == (batch_size, num_patches, dim_interface)
    print("Shape tests passed!")
    
    # Visualize input image
    print("\nVisualizing input image...")
    visualize_image(x, "Input Image")
    
    # Test forward pass values
    assert not torch.allclose(out, torch.zeros_like(out))
    assert torch.isfinite(out).all()
    print("Value tests passed!")
    
    # Test gradients
    x = torch.randn(batch_size, in_channels, img_size, img_size, requires_grad=True)
    out = model(x)
    loss = out.sum()
    loss.backward()
    
    assert x.grad is not None
    assert not torch.allclose(x.grad, torch.zeros_like(x.grad))
    print("Gradient tests passed!")
    
    # Test differentiability
    x = torch.randn(batch_size, in_channels, img_size, img_size, requires_grad=True)
    out = model(x)
    assert out.requires_grad
    assert out.grad_fn is not None
    print("Differentiability tests passed!")
    
    # Test positional embedding
    # Create two identical inputs
    x1 = torch.randn(batch_size, in_channels, img_size, img_size)
    x2 = x1.clone()
    
    # Get outputs
    out1 = model(x1)
    out2 = model(x2)
    
    # Outputs should be identical for identical inputs
    assert torch.allclose(out1, out2)
    print("Positional embedding tests passed!")
    
    print("PatchEmbedWithPosition tests completed successfully!")

if __name__ == "__main__":
    test_jpg_folder_dataset()
    test_patch_embed_with_position() 

