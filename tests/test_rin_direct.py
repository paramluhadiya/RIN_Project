import os
import sys
import torch

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# Import the RIN model
from src.models.components.RIN import RIN

def test_rin():
    """Test the RIN model directly."""
    print("Testing RIN model initialization...")
    
    # Initialize parameters with deliberately different dimensions
    latent_dim = 128
    interface_dim = 64  # Different from latent_dim
    num_heads = 4
    num_compute_cycles = 4
    n_rin_blocks = 4
    latent_seq_length = 100  # Fixed value
    img_size = 224
    patch_size = 16
    interface_seq_length = (img_size // patch_size) ** 2  # 196, different from latent_seq_length
    hidden_dim = 512
    
    # Verify dimensions are different
    assert latent_dim != interface_dim, "Latent and interface dimensions should be different"
    assert latent_seq_length != interface_seq_length, "Latent and interface sequence lengths should be different"
    
    # Create RIN model
    rin_model = RIN(
        latent_dim=latent_dim,
        interface_dim=interface_dim,
        num_heads=num_heads,
        num_compute_cycles=num_compute_cycles,
        n_rin_blocks=n_rin_blocks,
        latent_seq_length=latent_seq_length,
        img_size=img_size,
        patch_size=patch_size,
        hidden_dim=hidden_dim
    )
    
    # Test initialization
    assert rin_model.latent_dim == latent_dim
    assert rin_model.interface_dim == interface_dim
    assert rin_model.num_heads == num_heads
    assert rin_model.num_compute_cycles == num_compute_cycles
    assert rin_model.n_rin_blocks == n_rin_blocks
    assert rin_model.latent_seq_length == latent_seq_length
    assert rin_model.interface_seq_length == interface_seq_length
    assert rin_model.img_size == img_size
    assert rin_model.patch_size == patch_size
    assert rin_model.hidden_dim == hidden_dim
    print("Initialization tests passed!")
    
    # Test forward pass shape
    print("\nTesting forward pass shape...")
    batch_size = 8
    x = torch.randn(batch_size, 3, img_size, img_size)
    z = torch.randn(batch_size, latent_seq_length, latent_dim)
    
    print("Input image shape: ", x.shape)
    print("Input latent shape: ", z.shape)
    
    # Forward pass
    ep, z_last = rin_model(x, z)
    
    print("Output epsilon shape: ", ep.shape)
    print("Output latent shape: ", z_last.shape)
    
    # Verify output shapes and dimensions remain different
    assert ep.shape == (batch_size, 3, img_size, img_size)
    assert z_last.shape == (batch_size, latent_seq_length, latent_dim)
    assert z_last.shape[1:] != (interface_seq_length, interface_dim), "Latent dimensions should not match interface dimensions"
    print("Shape tests passed!")
    
    # Test forward pass values
    print("\nTesting forward pass values...")
    batch_size = 2
    x = torch.ones(batch_size, 3, img_size, img_size)
    z = torch.ones(batch_size, latent_seq_length, latent_dim)
    
    ep, z_last = rin_model(x, z)
    
    # Check that outputs are not all zeros or ones
    assert not torch.allclose(ep, torch.zeros_like(ep))
    assert not torch.allclose(ep, torch.ones_like(ep))
    assert not torch.allclose(z_last, torch.zeros_like(z_last))
    assert not torch.allclose(z_last, torch.ones_like(z_last))
    
    # Check for finite values
    assert torch.isfinite(ep).all()
    assert torch.isfinite(z_last).all()
    print("Value tests passed!")
    
    # Test gradients
    print("\nTesting gradients...")
    x = torch.randn(batch_size, 3, img_size, img_size, requires_grad=True)
    z = torch.randn(batch_size, latent_seq_length, latent_dim, requires_grad=True)
    
    ep, z_last = rin_model(x, z)
    loss = ep.sum() + z_last.sum()
    loss.backward()
    
    assert x.grad is not None
    assert z.grad is not None
    assert not torch.allclose(x.grad, torch.zeros_like(x.grad))
    assert not torch.allclose(z.grad, torch.zeros_like(z.grad))
    print("Gradient tests passed!")
    
    # Test differentiability
    print("\nTesting differentiability...")
    x = torch.randn(batch_size, 3, img_size, img_size, requires_grad=True)
    z = torch.randn(batch_size, latent_seq_length, latent_dim, requires_grad=True)
    
    ep, z_last = rin_model(x, z)
    assert ep.requires_grad
    assert z_last.requires_grad
    assert ep.grad_fn is not None
    assert z_last.grad_fn is not None
    print("Differentiability tests passed!")
    
    # Test different batch sizes
    print("\nTesting different batch sizes...")
    batch_sizes = [1, 2, 4, 8]
    for bs in batch_sizes:
        x = torch.randn(bs, 3, img_size, img_size)
        z = torch.randn(bs, latent_seq_length, latent_dim)
        
        ep, z_last = rin_model(x, z)
        assert ep.shape == (bs, 3, img_size, img_size)
        assert z_last.shape == (bs, latent_seq_length, latent_dim)
    print("Batch size tests passed!")
    
    print("\nAll tests passed successfully!")

if __name__ == "__main__":
    test_rin() 