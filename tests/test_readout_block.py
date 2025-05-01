import os
import sys
import torch
import matplotlib.pyplot as plt
import numpy as np

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# Import the component to test
from src.models.components.Readout_block import ReadoutBlock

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

def test_readout_block():
    """Test the ReadoutBlock module."""
    print("Testing ReadoutBlock...")
    
    # Test initialization
    interface_dim = 64
    img_size = 224
    patch_size = 8
    out_channels = 3
    hidden_dim = 512
    
    model = ReadoutBlock(
        interface_dim=interface_dim,
        img_size=img_size,
        patch_size=patch_size,
        out_channels=out_channels,
        hidden_dim=hidden_dim
    )
    
    # Test components
    assert isinstance(model.mlp, torch.nn.Module)
    print("Component initialization tests passed!")
    
    # Test forward pass shape
    batch_size = 4
    num_patches = (img_size // patch_size) ** 2
    x = torch.randn(batch_size, num_patches, interface_dim)
    out = model(x)
    
    assert out.shape == (batch_size, out_channels, img_size, img_size)
    print("Shape tests passed!")
    
    # Visualize output
    print("\nVisualizing output image...")
    visualize_image(out, "Readout Block Output")
    
    # Test forward pass values
    assert not torch.allclose(out, torch.zeros_like(out))
    assert torch.isfinite(out).all()
    print("Value tests passed!")
    
    # Test gradients
    x = torch.randn(batch_size, num_patches, interface_dim, requires_grad=True)
    out = model(x)
    loss = out.sum()
    loss.backward()
    
    assert x.grad is not None
    assert not torch.allclose(x.grad, torch.zeros_like(x.grad))
    print("Gradient tests passed!")
    
    # Test differentiability
    x = torch.randn(batch_size, num_patches, interface_dim, requires_grad=True)
    out = model(x)
    assert out.requires_grad
    assert out.grad_fn is not None
    print("Differentiability tests passed!")
    
    # Test consistency
    # Create two identical inputs
    x1 = torch.randn(batch_size, num_patches, interface_dim)
    x2 = x1.clone()
    
    # Get outputs
    out1 = model(x1)
    out2 = model(x2)
    
    # Outputs should be identical for identical inputs
    assert torch.allclose(out1, out2)
    print("Consistency tests passed!")
    
    print("ReadoutBlock tests completed successfully!")

if __name__ == "__main__":
    test_readout_block() 