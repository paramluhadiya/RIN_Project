import os
import sys
import torch

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# Import the Compute class directly
from src.models.components.RIN_block import Compute

def test_compute():
    """Test the Compute module directly."""
    print("Testing Compute module initialization...")
    latent_dim = 64
    num_heads = 4
    num_compute_cycles = 3
    
    compute_module = Compute(latent_dim, num_heads, num_compute_cycles)
    
    # Test initialization
    assert compute_module.latent_dim == latent_dim
    assert compute_module.num_heads == num_heads
    assert compute_module.num_compute_cycles == num_compute_cycles
    assert len(compute_module.compute_blocks) == num_compute_cycles
    
    # Test each block's components
    for block in compute_module.compute_blocks:
        assert isinstance(block[0], torch.nn.LayerNorm)  # pre norm
        assert isinstance(block[1], torch.nn.MultiheadAttention)  # MHA
        assert isinstance(block[2], torch.nn.LayerNorm)  # post norm
        assert block[1].embed_dim == latent_dim
        assert block[1].num_heads == num_heads
        assert block[1].batch_first == True
    print("Initialization tests passed!")
    
    # Test forward pass shape
    print("\nTesting forward pass shape...")
    batch_size = 8
    seq_len = 10
    latent_input = torch.randn(batch_size, seq_len, latent_dim)
    
    output = compute_module(latent_input)
    assert output.shape == (batch_size, seq_len, latent_dim)
    print("Shape tests passed!")
    
    # Test forward pass values
    print("\nTesting forward pass values...")
    batch_size = 2
    seq_len = 3
    latent_input = torch.ones(batch_size, seq_len, latent_dim)
    
    output = compute_module(latent_input)
    assert not torch.allclose(output, torch.zeros_like(output))
    assert not torch.allclose(output, torch.ones_like(output))
    assert torch.isfinite(output).all()
    print("Value tests passed!")
    
    # Test gradients
    print("\nTesting gradients...")
    latent_input = torch.randn(batch_size, seq_len, latent_dim, requires_grad=True)
    
    output = compute_module(latent_input)
    loss = output.sum()
    loss.backward()
    
    assert latent_input.grad is not None
    assert not torch.allclose(latent_input.grad, torch.zeros_like(latent_input.grad))
    print("Gradient tests passed!")
    
    # Test differentiability
    print("\nTesting differentiability...")
    latent_input = torch.randn(batch_size, seq_len, latent_dim, requires_grad=True)
    
    output = compute_module(latent_input)
    assert output.requires_grad
    assert output.grad_fn is not None
    print("Differentiability tests passed!")
    
    # Test residual connections
    print("\nTesting residual connections...")
    # Create a copy of the input
    latent_input = torch.randn(batch_size, seq_len, latent_dim)
    input_copy = latent_input.clone()
    
    # Pass through one compute block
    block = compute_module.compute_blocks[0]
    # Pre norm
    x = block[0](latent_input)
    # MHA with residual
    x = x + block[1](query=x, key=x, value=x)[0]
    # Post norm
    x = block[2](x)
    # MLP with residual
    x = x + block[3](x)
    
    # Check that the output is not the same as input (transformation happened)
    assert not torch.allclose(x, input_copy)
    # Check that the output is not too different from input (residual connection worked)
    assert torch.allclose(x, input_copy, rtol=1.0, atol=1.0)
    print("Residual connection tests passed!")
    
    print("\nAll tests passed successfully!")

if __name__ == "__main__":
    test_compute() 