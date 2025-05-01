import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    A basic Multi-Layer Perceptron (MLP) with 3 linear layers and ReLU activations.
    
    Args:
        input_dim (int): Dimension of the input features
        hidden_dim (int): Dimension of the hidden layers
        output_dim (int): Dimension of the output
        dropout_rate (float, optional): Dropout rate for regularization. Defaults to 0.1.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_rate=0.0):
        super(MLP, self).__init__()
        
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, output_dim)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x):
        """
        Forward pass through the MLP.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim)
            
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_dim)
        """
        x = self.relu(self.layer1(x))
        x = self.dropout(x)
        
        x = self.relu(self.layer2(x))
        x = self.dropout(x)
        
        x = self.layer3(x)  # No activation on the output layer
        
        return x

