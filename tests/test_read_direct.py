import os
import sys
import torch

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# Import the Read class directly
from src.models.components.RIN_block import Read

def test_read():
    """Test the Read module directly."""
    print("Testing Read module initialization...")
    latent_dim = 64
    interface_dim = 32
    num_heads = 4
    
    read_module = Read(latent_dim, interface_dim, num_heads)
    
    # Test initialization
    assert read_module.latent_dim == latent_dim
    assert read_module.interface_dim == interface_dim
    assert read_module.num_heads == num_heads
    assert isinstance(read_module.pre_norm, torch.nn.LayerNorm)
    assert isinstance(read_module.post_norm, torch.nn.LayerNorm)
    assert isinstance(read_module.cross_MHA_read, torch.nn.MultiheadAttention)
    assert read_module.cross_MHA_read.embed_dim == latent_dim
    assert read_module.cross_MHA_read.kdim == interface_dim
    assert read_module.cross_MHA_read.vdim == interface_dim
    assert read_module.cross_MHA_read.num_heads == num_heads
    print("Initialization tests passed!")
    
    # Test forward pass shape
    print("\nTesting forward pass shape...")
    batch_size = 8
    seq_len_latent = 10
    seq_len_interface = 5
    latent_input = torch.randn(batch_size, seq_len_latent, latent_dim)
    interface_input = torch.randn(batch_size, seq_len_interface, interface_dim)
    
    print("latent_input shape: ", latent_input.shape)
    print("interface_input shape: ", interface_input.shape)
    output = read_module(latent_input, interface_input)
    print("output shape: ", output.shape)
    assert output.shape == (batch_size, seq_len_latent, latent_dim)
    print("Shape tests passed!")
    
    # Test forward pass values
    print("\nTesting forward pass values...")
    batch_size = 2
    seq_len = 3
    latent_input = torch.ones(batch_size, seq_len, latent_dim)
    interface_input = torch.ones(batch_size, seq_len, interface_dim)
    
    output = read_module(latent_input, interface_input)
    assert not torch.allclose(output, torch.zeros_like(output))
    assert not torch.allclose(output, torch.ones_like(output))
    assert torch.isfinite(output).all()
    print("Value tests passed!")
    
    # Test gradients
    print("\nTesting gradients...")
    latent_input = torch.randn(batch_size, seq_len, latent_dim, requires_grad=True)
    interface_input = torch.randn(batch_size, seq_len, interface_dim)
    
    output = read_module(latent_input, interface_input)
    loss = output.sum()
    loss.backward()
    
    assert latent_input.grad is not None
    assert not torch.allclose(latent_input.grad, torch.zeros_like(latent_input.grad))
    print("Gradient tests passed!")
    
    # Test differentiability
    print("\nTesting differentiability...")
    latent_input = torch.randn(batch_size, seq_len, latent_dim, requires_grad=True)
    interface_input = torch.randn(batch_size, seq_len, interface_dim)
    
    output = read_module(latent_input, interface_input)
    assert output.requires_grad
    assert output.grad_fn is not None
    print("Differentiability tests passed!")
    
    print("\nAll tests passed successfully!")

if __name__ == "__main__":
    test_read() 