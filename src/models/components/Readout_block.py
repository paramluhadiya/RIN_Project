# This is a block that takes in an interface token and outputs an estimate of the noise in the image. 
# Output shape is same as image shape, ie, (B, 3, H, W)

import torch
import torch.nn as nn
import einops as ep
from .MLP import MLP

class ReadoutBlock(nn.Module):
    """
    A block that takes in interface tokens and outputs a noise image estimate.
    The noise image has the same dimensions as the input images to Input_processing_block.
    
    Args:
        interface_dim (int): Dimension of the interface tokens
        img_size (int): Size of the output image (assumed square)
        patch_size (int): Size of the patches used in the input processing
        out_channels (int): Number of channels in the output image (typically 3 for RGB)
        hidden_dim (int): Hidden dimension for the MLP
    """
    def __init__(
        self,
        interface_dim: int,
        img_size: int,
        patch_size: int,
        out_channels: int = 3,
        hidden_dim: int = 512
    ):
        super().__init__()
        
        self.interface_dim = interface_dim
        self.img_size = img_size
        self.out_channels = out_channels
        self.patch_size = patch_size
        
        # Calculate the number of patches
        # This is also the sequence length for interface tokens.
        self.num_patches = (img_size // patch_size) ** 2
        # Calculate input dimension for MLP
        mlp_input_dim = interface_dim * self.num_patches
        # Calculate output dimension for MLP
        mlp_output_dim = out_channels * img_size * img_size
        
        # Use the existing MLP class
        self.mlp = MLP(
            input_dim=mlp_input_dim,
            hidden_dim=hidden_dim,
            output_dim=mlp_output_dim
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the ReadoutBlock.
        
        Args:
            x (torch.Tensor): Interface tokens of shape (B, num_patches, interface_dim)
            
        Returns:
            torch.Tensor: Noise image estimate of shape (B, out_channels, img_size, img_size)
        """
        # Flatten the interface tokens
        x = ep.rearrange(x, 'b n d -> b (n d)')
        
        # Pass through MLP
        x = self.mlp(x)
        
        # Reshape to image dimensions using einops
        x = ep.rearrange(x, 'b (c h w) -> b c h w', 
                        c=self.out_channels, 
                        h=self.img_size, 
                        w=self.img_size)
        
        return x



