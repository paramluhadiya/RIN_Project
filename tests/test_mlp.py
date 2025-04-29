import pytest
import torch
from src.models.components.MLP import MLP

def test_mlp_output_shape():
    """Test if MLP produces expected output shape"""
    batch_size = 32
    input_dim = 10
    hidden_dim = 64
    output_dim = 2
    
    # Initialize model
    model = MLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
    
    # Create dummy input
    x = torch.randn(batch_size, input_dim)
    
    # Get output
    output = model(x)
    
    # Check output shape
    assert output.shape == (batch_size, output_dim)

def test_mlp_forward_pass():
    """Test if MLP can perform a forward pass without errors"""
    model = MLP(input_dim=5, hidden_dim=32, output_dim=3)
    x = torch.randn(16, 5)  # batch_size=16, input_dim=5
    
    try:
        output = model(x)
        assert True
    except Exception as e:
        pytest.fail(f"Forward pass failed with error: {str(e)}")

def test_mlp_parameters():
    """Test if MLP parameters are properly initialized"""
    input_dim = 10
    hidden_dim = 20
    output_dim = 5
    
    model = MLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
    
    # Check layer dimensions
    assert model.layer1.in_features == input_dim
    assert model.layer1.out_features == hidden_dim
    assert model.layer2.in_features == hidden_dim
    assert model.layer2.out_features == hidden_dim
    assert model.layer3.in_features == hidden_dim
    assert model.layer3.out_features == output_dim

def test_mlp_dropout():
    """Test if dropout behaves differently in train vs eval mode"""
    model = MLP(input_dim=10, hidden_dim=20, output_dim=5, dropout_rate=0.5)
    x = torch.randn(100, 10)
    
    # Training mode
    model.train()
    out1 = model(x)
    out2 = model(x)
    
    # Outputs should be different in training mode due to dropout
    assert not torch.allclose(out1, out2)
    
    # Evaluation mode
    model.eval()
    out1 = model(x)
    out2 = model(x)
    
    # Outputs should be identical in eval mode
    assert torch.allclose(out1, out2)

def test_mlp_gradient_flow():
    """Test if gradients can flow through the network"""
    model = MLP(input_dim=10, hidden_dim=20, output_dim=5)
    x = torch.randn(32, 10, requires_grad=True)
    
    output = model(x)
    loss = output.sum()
    loss.backward()
    
    # Check if gradients are computed
    for param in model.parameters():
        assert param.grad is not None
        assert not torch.allclose(param.grad, torch.zeros_like(param.grad))
