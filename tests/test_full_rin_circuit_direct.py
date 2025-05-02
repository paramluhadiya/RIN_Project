import os
import sys
import torch

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# Import the Full_RIN_Circuit class directly
from src.models.components.Full_RIN_Circuit import Full_RIN_Circuit

def test_full_rin_circuit():
    """Test the Full_RIN_Circuit module directly."""
    print("Testing Full_RIN_Circuit module initialization...")
    latent_dim = 128
    interface_dim = 64  # Different from latent_dim
    num_heads = 4
    num_compute_cycles = 3
    n_rin_blocks = 2
    latent_seq_length = 100  # Fixed hyperparameter
    interface_seq_length = 196  # Different from latent_seq_length
    
    # Verify dimensions are different
    assert latent_dim != interface_dim, "Latent and interface dimensions should be different"
    assert latent_seq_length != interface_seq_length, "Latent and interface sequence lengths should be different"
    
    rin_circuit = Full_RIN_Circuit(latent_dim, interface_dim, num_heads, num_compute_cycles, n_rin_blocks, latent_seq_length)
    
    # Test initialization
    assert rin_circuit.latent_dim == latent_dim
    assert rin_circuit.interface_dim == interface_dim
    assert rin_circuit.num_heads == num_heads
    assert rin_circuit.num_compute_cycles == num_compute_cycles
    assert rin_circuit.n_rin_blocks == n_rin_blocks
    assert rin_circuit.latent_seq_length == latent_seq_length
    
    # Test components
    assert isinstance(rin_circuit.initial_latent, torch.nn.Parameter)
    assert rin_circuit.initial_latent.shape == (1, latent_seq_length, latent_dim)
    assert isinstance(rin_circuit.latent_init_mlp, torch.nn.Module)
    assert isinstance(rin_circuit.latent_init_layer_norm, torch.nn.LayerNorm)
    assert len(rin_circuit.rin_blocks) == n_rin_blocks
    print("Initialization tests passed!")
    
    # Test forward pass shape
    print("\nTesting forward pass shape...")
    batch_size = 8
    interface = torch.randn(batch_size, interface_seq_length, interface_dim)
    prev_latent = torch.randn(batch_size, latent_seq_length, latent_dim)
    
    latent_output, interface_output = rin_circuit(interface, prev_latent)
    
    # Verify output shapes and dimensions remain different
    assert latent_output.shape == (batch_size, latent_seq_length, latent_dim)
    assert interface_output.shape == (batch_size, interface_seq_length, interface_dim)
    assert latent_output.shape[1:] != interface_output.shape[1:], "Latent and interface dimensions should remain different"
    print("Shape tests passed!")
    
    # Test forward pass values
    print("\nTesting forward pass values...")
    batch_size = 2
    interface = torch.ones(batch_size, interface_seq_length, interface_dim)
    prev_latent = torch.ones(batch_size, latent_seq_length, latent_dim)
    
    latent_output, interface_output = rin_circuit(interface, prev_latent)
    assert not torch.allclose(latent_output, torch.zeros_like(latent_output))
    assert not torch.allclose(latent_output, torch.ones_like(latent_output))
    assert not torch.allclose(interface_output, torch.zeros_like(interface_output))
    assert not torch.allclose(interface_output, torch.ones_like(interface_output))
    assert torch.isfinite(latent_output).all()
    assert torch.isfinite(interface_output).all()
    print("Value tests passed!")
    
    # Test gradients
    print("\nTesting gradients...")
    interface = torch.randn(batch_size, interface_seq_length, interface_dim, requires_grad=True)
    prev_latent = torch.randn(batch_size, latent_seq_length, latent_dim, requires_grad=True)
    
    latent_output, interface_output = rin_circuit(interface, prev_latent)
    loss = latent_output.sum() + interface_output.sum()
    loss.backward()
    
    assert interface.grad is not None
    assert prev_latent.grad is not None
    assert not torch.allclose(interface.grad, torch.zeros_like(interface.grad))
    assert not torch.allclose(prev_latent.grad, torch.zeros_like(prev_latent.grad))
    print("Gradient tests passed!")
    
    # Test differentiability
    print("\nTesting differentiability...")
    interface = torch.randn(batch_size, interface_seq_length, interface_dim, requires_grad=True)
    prev_latent = torch.randn(batch_size, latent_seq_length, latent_dim, requires_grad=True)
    
    latent_output, interface_output = rin_circuit(interface, prev_latent)
    assert latent_output.requires_grad
    assert interface_output.requires_grad
    assert latent_output.grad_fn is not None
    assert interface_output.grad_fn is not None
    print("Differentiability tests passed!")
    
    # Test initial latent broadcasting
    print("\nTesting initial latent broadcasting...")
    # Try different batch sizes
    batch_sizes = [1, 4, 8]
    
    for bs in batch_sizes:
        interface = torch.randn(bs, interface_seq_length, interface_dim)
        prev_latent = torch.randn(bs, latent_seq_length, latent_dim)
        latent_output, interface_output = rin_circuit(interface, prev_latent)
        assert latent_output.shape == (bs, latent_seq_length, latent_dim)
        assert interface_output.shape == (bs, interface_seq_length, interface_dim)
    print("Broadcasting tests passed!")
    
    # Test multiple RIN blocks
    print("\nTesting multiple RIN blocks...")
    # Create a circuit with more blocks
    more_blocks = Full_RIN_Circuit(latent_dim, interface_dim, num_heads, num_compute_cycles, n_rin_blocks + 1, latent_seq_length)
    
    # Get outputs with different number of blocks
    interface = torch.randn(batch_size, interface_seq_length, interface_dim)
    prev_latent = torch.randn(batch_size, latent_seq_length, latent_dim)
    
    latent_output1, interface_output1 = rin_circuit(interface, prev_latent)
    latent_output2, interface_output2 = more_blocks(interface, prev_latent)
    
    # Outputs should be different due to different number of blocks
    assert not torch.allclose(latent_output1, latent_output2)
    assert not torch.allclose(interface_output1, interface_output2)
    print("Multiple blocks tests passed!")
    
    # Test residual connections and gradient stability
    print("\nTesting residual connections and gradient stability...")
    # Create circuits with different numbers of blocks
    block_counts = [1, 2, 4, 8]
    batch_size = 4
    
    # Initialize inputs
    interface = torch.randn(batch_size, interface_seq_length, interface_dim, requires_grad=True)
    prev_latent = torch.randn(batch_size, latent_seq_length, latent_dim, requires_grad=True)
    
    # Store results for each block count
    results = []
    
    for n_blocks in block_counts:
        print(f"\nTesting with {n_blocks} blocks:")
        circuit = Full_RIN_Circuit(latent_dim, interface_dim, num_heads, num_compute_cycles, n_blocks, latent_seq_length)
        
        # Forward pass
        latent_output, interface_output = circuit(interface, prev_latent)
        
        # Compute loss and gradients
        loss = latent_output.sum() + interface_output.sum()
        loss.backward()
        
        # Calculate statistics
        latent_norm = torch.norm(latent_output)
        interface_norm = torch.norm(interface_output)
        latent_grad_norm = torch.norm(interface.grad)
        interface_grad_norm = torch.norm(prev_latent.grad)
        
        print(f"Output norms - Latent: {latent_norm:.4f}, Interface: {interface_norm:.4f}")
        print(f"Gradient norms - Latent: {latent_grad_norm:.4f}, Interface: {interface_grad_norm:.4f}")
        
        # Store results
        results.append({
            'n_blocks': n_blocks,
            'latent_norm': latent_norm.item(),
            'interface_norm': interface_norm.item(),
            'latent_grad_norm': latent_grad_norm.item(),
            'interface_grad_norm': interface_grad_norm.item()
        })
        
        # Clear gradients for next iteration
        interface.grad.zero_()
        prev_latent.grad.zero_()
    
    # Analyze results
    print("\nAnalyzing gradient stability across block counts:")
    for i in range(1, len(results)):
        prev = results[i-1]
        curr = results[i]
        
        # Check if norms are growing exponentially
        latent_growth = curr['latent_norm'] / prev['latent_norm']
        interface_growth = curr['interface_norm'] / prev['interface_norm']
        latent_grad_growth = curr['latent_grad_norm'] / prev['latent_grad_norm']
        interface_grad_growth = curr['interface_grad_norm'] / prev['interface_grad_norm']
        
        print(f"\nGrowth from {prev['n_blocks']} to {curr['n_blocks']} blocks:")
        print(f"Output growth - Latent: {latent_growth:.4f}, Interface: {interface_growth:.4f}")
        print(f"Gradient growth - Latent: {latent_grad_growth:.4f}, Interface: {interface_grad_growth:.4f}")
        
        # Assert that growth is not exponential
        assert latent_growth < 2.0, f"Latent output growth too large: {latent_growth}"
        assert interface_growth < 2.0, f"Interface output growth too large: {interface_growth}"
        assert latent_grad_growth < 2.0, f"Latent gradient growth too large: {latent_grad_growth}"
        assert interface_grad_growth < 2.0, f"Interface gradient growth too large: {interface_grad_growth}"
    
    print("Residual connection and gradient stability tests passed!")
    
    print("\nAll tests passed successfully!")

if __name__ == "__main__":
    test_full_rin_circuit() 