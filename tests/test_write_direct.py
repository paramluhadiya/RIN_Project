import os
import sys
import torch

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# Import the Write class directly
from src.models.components.RIN_block import Write

def test_write():
    """Test the Write module directly."""
    print("Testing Write module initialization...")
    latent_dim = 64
    interface_dim = 32
    num_heads = 4
    
    write_module = Write(latent_dim, interface_dim, num_heads)
    
    # Test initialization
    assert write_module.latent_dim == latent_dim
    assert write_module.interface_dim == interface_dim
    assert write_module.num_heads == num_heads
    
    # Test components
    assert isinstance(write_module.pre_norm, torch.nn.LayerNorm)
    assert isinstance(write_module.cross_MHA_write, torch.nn.MultiheadAttention)
    assert isinstance(write_module.post_norm, torch.nn.LayerNorm)
    assert isinstance(write_module.MLP, torch.nn.Module)
    
    # Test MHA configuration
    assert write_module.cross_MHA_write.embed_dim == interface_dim
    assert write_module.cross_MHA_write.kdim == latent_dim
    assert write_module.cross_MHA_write.vdim == latent_dim
    assert write_module.cross_MHA_write.num_heads == num_heads
    assert write_module.cross_MHA_write.batch_first == True
    print("Initialization tests passed!")
    
    # Test forward pass shape
    print("\nTesting forward pass shape...")
    batch_size = 8
    seq_len = 10
    latent_input = torch.randn(batch_size, seq_len, latent_dim)
    interface_input = torch.randn(batch_size, seq_len, interface_dim)
    
    output = write_module(latent_input, interface_input)
    assert output.shape == (batch_size, seq_len, interface_dim)
    print("Shape tests passed!")
    
    # Test forward pass values
    print("\nTesting forward pass values...")
    batch_size = 2
    seq_len = 3
    latent_input = torch.ones(batch_size, seq_len, latent_dim)
    interface_input = torch.ones(batch_size, seq_len, interface_dim)
    
    output = write_module(latent_input, interface_input)
    assert not torch.allclose(output, torch.zeros_like(output))
    assert not torch.allclose(output, torch.ones_like(output))
    assert torch.isfinite(output).all()
    print("Value tests passed!")
    
    # Test gradients
    print("\nTesting gradients...")
    latent_input = torch.randn(batch_size, seq_len, latent_dim)
    interface_input = torch.randn(batch_size, seq_len, interface_dim, requires_grad=True)
    
    output = write_module(latent_input, interface_input)
    loss = output.sum()
    loss.backward()
    
    assert interface_input.grad is not None
    assert not torch.allclose(interface_input.grad, torch.zeros_like(interface_input.grad))
    print("Gradient tests passed!")
    
    # Test differentiability
    print("\nTesting differentiability...")
    latent_input = torch.randn(batch_size, seq_len, latent_dim)
    interface_input = torch.randn(batch_size, seq_len, interface_dim, requires_grad=True)
    
    output = write_module(latent_input, interface_input)
    assert output.requires_grad
    assert output.grad_fn is not None
    print("Differentiability tests passed!")
    
    # Test residual connections
    print("\nTesting residual connections...")
    # Create a copy of the input
    latent_input = torch.randn(batch_size, seq_len, latent_dim)
    interface_input = torch.randn(batch_size, seq_len, interface_dim)
    input_copy = interface_input.clone()
    
    # Pass through the write module
    output = write_module(latent_input, interface_input)
    
    # Check that the output is not the same as input (transformation happened)
    assert not torch.allclose(output, input_copy)
    # Check that the output is not too different from input (residual connection worked)
    assert torch.allclose(output, input_copy, rtol=1.0, atol=1.0)
    print("Residual connection tests passed!")
    
    # Test cross-attention behavior
    print("\nTesting cross-attention behavior...")
    # Create distinct latent and interface inputs
    latent_input = torch.randn(batch_size, seq_len, latent_dim)
    interface_input = torch.randn(batch_size, seq_len, interface_dim)
    
    # Get output
    output1 = write_module(latent_input, interface_input)
    
    # Change latent input and get new output
    latent_input_modified = latent_input + 1.0
    output2 = write_module(latent_input_modified, interface_input)
    
    # Outputs should be different due to cross-attention
    assert not torch.allclose(output1, output2)
    print("Cross-attention tests passed!")
    
    print("\nAll tests passed successfully!")

if __name__ == "__main__":
    test_write() 