import os
import sys
import torch
import pytest
from torch import nn

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# Import the RIN model
from src.models.components.RIN import RIN

@pytest.fixture
def rin_model():
    """Fixture to create a RIN model with default parameters."""
    return RIN(
        latent_dim=128,
        interface_dim=128,
        num_heads=4,
        num_compute_cycles=4,
        n_rin_blocks=4,
        img_size=224,
        patch_size=16,
        hidden_dim=512
    )

@pytest.fixture
def sample_input():
    """Fixture to create sample input tensors."""
    batch_size = 2
    img_size = 224
    latent_dim = 128
    latent_seq_length = 100  # Fixed value instead of deriving from patch size
    interface_seq_length = (img_size // 16) ** 2  # patch_size=16
    
    # Create random image tensor
    x = torch.randn(batch_size, 3, img_size, img_size)
    
    # Create random latent tensor
    z = torch.randn(batch_size, latent_seq_length, latent_dim)
    
    return x, z

def test_rin_initialization(rin_model):
    """Test that the RIN model initializes correctly with all components."""
    assert isinstance(rin_model.input_processing_block, nn.Module)
    assert isinstance(rin_model.full_rin_circuit, nn.Module)
    assert isinstance(rin_model.readout_block, nn.Module)
    
    # Check dimensions
    assert rin_model.latent_dim == 128
    assert rin_model.interface_dim == 128
    assert rin_model.num_heads == 4
    assert rin_model.num_compute_cycles == 4
    assert rin_model.n_rin_blocks == 4
    assert rin_model.latent_seq_length == 100  # Fixed value
    assert rin_model.interface_seq_length == (224 // 16) ** 2  # Derived from patch size
    assert rin_model.img_size == 224
    assert rin_model.patch_size == 16
    assert rin_model.hidden_dim == 512

def test_rin_forward_pass(rin_model, sample_input):
    """Test the forward pass of the RIN model."""
    x, z = sample_input
    
    # Forward pass
    ep, z_last = rin_model(x, z)
    
    # Check output shapes
    batch_size = x.shape[0]
    assert ep.shape == (batch_size, 3, 224, 224)  # Same as input image shape
    assert z_last.shape == z.shape  # Same as input latent shape

def test_rin_different_batch_sizes(rin_model):
    """Test that the RIN model works with different batch sizes."""
    batch_sizes = [1, 2, 4, 8]
    img_size = 224
    latent_dim = 128
    latent_seq_length = 100  # Fixed hyperparameter
    interface_seq_length = (img_size // 16) ** 2  # Calculated from image dimensions
    
    for batch_size in batch_sizes:
        x = torch.randn(batch_size, 3, img_size, img_size)
        z = torch.randn(batch_size, latent_seq_length, latent_dim)
        
        ep, z_last = rin_model(x, z)
        
        assert ep.shape == (batch_size, 3, img_size, img_size)
        assert z_last.shape == (batch_size, latent_seq_length, latent_dim)

def test_rin_device_consistency(rin_model, sample_input):
    """Test that the model works consistently on different devices."""
    devices = ['cpu']
    if torch.cuda.is_available():
        devices.append('cuda')
    
    x, z = sample_input
    
    for device in devices:
        rin_model = rin_model.to(device)
        x_device = x.to(device)
        z_device = z.to(device)
        
        ep, z_last = rin_model(x_device, z_device)
        
        assert ep.device.type == device
        assert z_last.device.type == device 