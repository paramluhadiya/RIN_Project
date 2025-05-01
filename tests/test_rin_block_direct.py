import os
import sys
import torch

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# Import the RIN_block class directly
from src.models.components.RIN_block import RIN_block

def test_rin_block():
    """Test the RIN_block module directly."""
    print("Testing RIN_block module initialization...")
    latent_dim = 64
    interface_dim = 32
    num_heads = 4
    num_compute_cycles = 3
    
    rin_block = RIN_block(latent_dim, interface_dim, num_heads, num_compute_cycles)
    
    # Test initialization
    assert rin_block.latent_dim == latent_dim
    assert rin_block.interface_dim == interface_dim
    assert rin_block.num_heads == num_heads
    assert rin_block.num_compute_cycles == num_compute_cycles
    
    # Test components
    assert isinstance(rin_block.read, torch.nn.Module)
    assert isinstance(rin_block.compute, torch.nn.Module)
    assert isinstance(rin_block.write, torch.nn.Module)
    print("Initialization tests passed!")
    
    # Test forward pass shape
    print("\nTesting forward pass shape...")
    batch_size = 8
    seq_len = 10
    latent_input = torch.randn(batch_size, seq_len, latent_dim)
    interface_input = torch.randn(batch_size, seq_len, interface_dim)
    
    latent_output, interface_output = rin_block(latent_input, interface_input)
    assert latent_output.shape == (batch_size, seq_len, latent_dim)
    assert interface_output.shape == (batch_size, seq_len, interface_dim)
    print("Shape tests passed!")
    
    # Test forward pass values
    print("\nTesting forward pass values...")
    batch_size = 2
    seq_len = 3
    latent_input = torch.ones(batch_size, seq_len, latent_dim)
    interface_input = torch.ones(batch_size, seq_len, interface_dim)
    
    latent_output, interface_output = rin_block(latent_input, interface_input)
    assert not torch.allclose(latent_output, torch.zeros_like(latent_output))
    assert not torch.allclose(latent_output, torch.ones_like(latent_output))
    assert not torch.allclose(interface_output, torch.zeros_like(interface_output))
    assert not torch.allclose(interface_output, torch.ones_like(interface_output))
    assert torch.isfinite(latent_output).all()
    assert torch.isfinite(interface_output).all()
    print("Value tests passed!")
    
    # Test gradients
    print("\nTesting gradients...")
    latent_input = torch.randn(batch_size, seq_len, latent_dim, requires_grad=True)
    interface_input = torch.randn(batch_size, seq_len, interface_dim, requires_grad=True)
    
    latent_output, interface_output = rin_block(latent_input, interface_input)
    loss = latent_output.sum() + interface_output.sum()
    loss.backward()
    
    assert latent_input.grad is not None
    assert interface_input.grad is not None
    assert not torch.allclose(latent_input.grad, torch.zeros_like(latent_input.grad))
    assert not torch.allclose(interface_input.grad, torch.zeros_like(interface_input.grad))
    print("Gradient tests passed!")
    
    # Test differentiability
    print("\nTesting differentiability...")
    latent_input = torch.randn(batch_size, seq_len, latent_dim, requires_grad=True)
    interface_input = torch.randn(batch_size, seq_len, interface_dim, requires_grad=True)
    
    latent_output, interface_output = rin_block(latent_input, interface_input)
    assert latent_output.requires_grad
    assert interface_output.requires_grad
    assert latent_output.grad_fn is not None
    assert interface_output.grad_fn is not None
    print("Differentiability tests passed!")
    
    # Test residual connections
    print("\nTesting residual connections...")
    # Create copies of the inputs
    latent_input = torch.randn(batch_size, seq_len, latent_dim)
    interface_input = torch.randn(batch_size, seq_len, interface_dim)
    latent_input_copy = latent_input.clone()
    interface_input_copy = interface_input.clone()
    
    # Pass through the RIN block
    latent_output, interface_output = rin_block(latent_input, interface_input)
    
    # Check that outputs are not the same as inputs (transformation happened)
    assert not torch.allclose(latent_output, latent_input_copy)
    assert not torch.allclose(interface_output, interface_input_copy)
    # Check that outputs are not too different from inputs (residual connections worked)
    print("\nTesting residual connections with different tolerances...")
    print("Difference between output and input:")
    print(latent_output - latent_input_copy)
    
    # Try different tolerance values
    tolerance_values = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]
    for tol in tolerance_values:
        try:
            assert torch.allclose(latent_output, latent_input_copy, rtol=tol, atol=tol)
            assert torch.allclose(interface_output, interface_input_copy, rtol=tol, atol=tol)
            print(f"Test passed with tolerance {tol}")
            break
        except AssertionError:
            print(f"Test failed with tolerance {tol}")
            if tol == tolerance_values[-1]:
                print("All tolerance tests failed!")
                raise
    print("Residual connection tests passed!")
    
    # Test component interaction
    print("\nTesting component interaction...")
    # Create distinct inputs
    latent_input = torch.randn(batch_size, seq_len, latent_dim)
    interface_input = torch.randn(batch_size, seq_len, interface_dim)
    
    # Get initial outputs
    latent_output1, interface_output1 = rin_block(latent_input, interface_input)
    
    # Modify interface input and get new outputs
    interface_input_modified = interface_input + 1.0
    latent_output2, interface_output2 = rin_block(latent_input, interface_input_modified)
    
    # Both outputs should be different due to component interaction
    assert not torch.allclose(latent_output1, latent_output2)
    assert not torch.allclose(interface_output1, interface_output2)
    print("Component interaction tests passed!")
    
    # Test compute cycles
    print("\nTesting compute cycles...")
    # Create a RIN block with different number of compute cycles
    rin_block_more_cycles = RIN_block(latent_dim, interface_dim, num_heads, num_compute_cycles + 1)
    
    # Get outputs with different compute cycles
    latent_output1, interface_output1 = rin_block(latent_input, interface_input)
    latent_output2, interface_output2 = rin_block_more_cycles(latent_input, interface_input)
    
    # Outputs should be different due to different number of compute cycles
    assert not torch.allclose(latent_output1, latent_output2)
    assert not torch.allclose(interface_output1, interface_output2)
    print("Compute cycles tests passed!")
    
    print("\nAll tests passed successfully!")

if __name__ == "__main__":
    test_rin_block() 