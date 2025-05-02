import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torchmetrics

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# Import the CelebaLitModule
from src.models.celeba_module import CelebaLitModule

# Create a simple mock network for testing
class MockNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1)
        self.latent_seq_length = 100  # Fixed value
        self.latent_dim = 128
        self.interface_dim = 64  # Different from latent_dim
        
    def forward(self, x, z):
        # Return mock outputs with correct shapes
        batch_size = x.shape[0]
        interface_seq_length = (x.shape[2] // 16) ** 2  # Different from latent_seq_length
        
        # Verify dimensions remain different
        assert self.latent_dim != self.interface_dim, "Latent and interface dimensions should be different"
        assert self.latent_seq_length != interface_seq_length, "Latent and interface sequence lengths should be different"
        
        epsilon_pred = self.conv(x)
        z_last = torch.randn(batch_size, self.latent_seq_length, self.latent_dim, device=x.device)
        return epsilon_pred, z_last

class MockTrainer:
    """Mock Lightning Trainer for testing."""
    def __init__(self, model):
        self.model = model
        self.global_step = 0
        self.logged_metrics = {}
        self.barebones = False  # Required for logging
        self.current_epoch = 0
        self.max_epochs = 100
        self.is_global_zero = True  # Assuming single process training
        self.strategy = None
        self.state = type('MockState', (), {'stage': 'train'})()  # Mock training state
        self._results = []  # Store training results
        
    def log(self, name, value, prog_bar=False):
        """Mock logging function."""
        self.logged_metrics[name] = value
        self._results.append({name: value})
        
    def save_checkpoint(self, filepath):
        """Mock checkpoint saving."""
        pass

def test_celeba_module():
    """Test the CelebaLitModule directly."""
    print("Testing CelebaLitModule initialization...")
    
    # Create mock components
    net = MockNetwork()
    optimizer = optim.Adam
    scheduler = optim.lr_scheduler.StepLR
    compile = False
    
    # Initialize module
    module = CelebaLitModule(net, optimizer, scheduler, compile)
    
    # Attach mock trainer
    mock_trainer = MockTrainer(module)
    module.trainer = mock_trainer
    
    # Test initialization
    assert isinstance(module.net, MockNetwork)
    assert module.criterion.__class__.__name__ == 'MSELoss'
    assert isinstance(module.train_loss, torchmetrics.MeanMetric)
    assert isinstance(module.val_loss, torchmetrics.MeanMetric)
    assert isinstance(module.test_loss, torchmetrics.MeanMetric)
    assert isinstance(module.val_loss_best, torchmetrics.MaxMetric)
    print("Initialization tests passed!")
    
    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 4
    img_size = 224
    interface_seq_length = (img_size // 16) ** 2  # This is correct for interface tokens
    latent_seq_length = net.latent_seq_length  # Using network's hyperparameter
    latent_dim = net.latent_dim  # Using network's hyperparameter
    
    x = torch.randn(batch_size, 3, img_size, img_size)
    z = torch.randn(batch_size, latent_seq_length, latent_dim)
    
    epsilon_pred, z_last = module.forward(x, z)
    
    assert epsilon_pred.shape == (batch_size, 3, img_size, img_size)
    assert z_last.shape == (batch_size, latent_seq_length, latent_dim)
    print("Forward pass tests passed!")
    
    # Test model step
    print("\nTesting model step...")
    batch = torch.randn(batch_size, 3, img_size, img_size)
    
    # Note: latent_seq_length should be a hyperparameter, not derived from patch size
    latent_seq_length = net.latent_seq_length  # Using the value from our MockNetwork
    latent_dim = net.latent_dim
    
    loss, epsilon_pred, epsilon, z_last = module.model_step(batch)
    
    print("Loss shape: ", loss.shape)
    print("Epsilon pred shape: ", epsilon_pred.shape)
    print("Epsilon shape: ", epsilon.shape)
    print("Z last shape: ", z_last.shape)
    
    assert isinstance(loss, torch.Tensor)
    assert loss.dim() == 0  # Scalar
    assert epsilon_pred.shape == (batch_size, 3, img_size, img_size)
    assert epsilon.shape == (batch_size, 3, img_size, img_size)
    assert z_last.shape == (batch_size, latent_seq_length, latent_dim)
    print("Model step tests passed!")
    
    # Test training step
    print("\nTesting training step...")
    batch_size = 4
    img_size = 224
    interface_seq_length = (img_size // 16) ** 2  # This is correct for interface tokens
    latent_seq_length = net.latent_seq_length  # Using network's hyperparameter
    latent_dim = net.latent_dim  # Using network's hyperparameter
    
    batch = torch.randn(batch_size, 3, img_size, img_size)
    z = torch.randn(batch_size, latent_seq_length, latent_dim)
    
    loss = module.training_step(batch, 0)
    
    assert isinstance(loss, torch.Tensor)
    assert loss.dim() == 0  # Scalar
    assert 'train_loss' in mock_trainer.logged_metrics, "Training loss should be logged"
    print("Training step tests passed!")
    
    # Test validation step
    print("\nTesting validation step...")
    batch_size = 4
    img_size = 224
    interface_seq_length = (img_size // 16) ** 2  # This is correct for interface tokens
    latent_seq_length = net.latent_seq_length  # Using network's hyperparameter
    latent_dim = net.latent_dim  # Using network's hyperparameter
    
    batch = torch.randn(batch_size, 3, img_size, img_size)
    z = torch.randn(batch_size, latent_seq_length, latent_dim)
    
    loss = module.validation_step(batch, 0)
    
    assert isinstance(loss, torch.Tensor)
    assert loss.dim() == 0  # Scalar
    assert 'val_loss' in mock_trainer.logged_metrics, "Validation loss should be logged"
    print("Validation step tests passed!")
    
    # Test optimizer configuration
    print("\nTesting optimizer configuration...")
    optimizer_config = module.configure_optimizers()
    
    assert "optimizer" in optimizer_config
    assert isinstance(optimizer_config["optimizer"], optim.Adam)
    print("Optimizer configuration tests passed!")
    
    print("\nAll tests passed successfully!")

if __name__ == "__main__":
    test_celeba_module() 