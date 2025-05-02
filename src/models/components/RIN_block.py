import torch
import torch.nn as nn
from .MLP import MLP


class Read(nn.Module):
    def __init__(self, latent_dim, interface_dim, num_heads):
        super().__init__()
        self.latent_dim = latent_dim
        self.interface_dim = interface_dim
        self.num_heads = num_heads
        # Norm before the cross attention
        self.pre_norm = nn.LayerNorm(latent_dim)
        self.cross_MHA_read = nn.MultiheadAttention(embed_dim=latent_dim,
                                                    num_heads=self.num_heads,
                                                    kdim=interface_dim,
                                                    vdim=interface_dim,
                                                    batch_first=True)
        # Norm after the cross attention
        self.post_norm = nn.LayerNorm(latent_dim)
        self.MLP = MLP(input_dim=latent_dim, hidden_dim=latent_dim, output_dim=latent_dim)

    def forward(self, latent_input, interface_input):
        # Pre norm
        latent_input_normed = self.pre_norm(latent_input)
        # Cross attention with residual connection
        latent_input = latent_input + self.cross_MHA_read(query=latent_input_normed, 
                                                          key=interface_input, 
                                                          value=interface_input)[0]
        # Norm after the cross attention
        latent_input_normed = self.post_norm(latent_input)
        # MLP with residual connection
        latent_input = latent_input + self.MLP(latent_input_normed)
        
        return latent_input


class Compute(nn.Module):
    def __init__(self, latent_dim, num_heads, num_compute_cycles):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.num_compute_cycles = num_compute_cycles
        
        # Now we want to do the attention and MLP block num_compute_cycles times
        self.compute_blocks = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(latent_dim),
                nn.MultiheadAttention(
                    embed_dim=latent_dim,
                    num_heads=self.num_heads,
                    batch_first=True
                ),
                nn.LayerNorm(latent_dim),
                MLP(input_dim=latent_dim, hidden_dim=latent_dim, output_dim=latent_dim)
            ]) for _ in range(num_compute_cycles)
        ])
        
    def forward(self, latent_input):
        for block in self.compute_blocks:
            # Pre norm  
            latent_input_normed = block[0](latent_input) 
            # Cross attention with residual connection
            latent_input = latent_input + block[1](query=latent_input_normed, 
                                                   key=latent_input_normed, 
                                                   value=latent_input_normed)[0] 
            # Post norm
            latent_input_normed = block[2](latent_input) 
            # MLP with residual connection
            latent_input = latent_input + block[3](latent_input_normed) 
        
        return latent_input


class Write(nn.Module):
    def __init__(self, latent_dim, interface_dim, num_heads):
        super().__init__()
        self.latent_dim = latent_dim
        self.interface_dim = interface_dim
        self.num_heads = num_heads
        
        # Norm before the cross attention
        self.pre_norm = nn.LayerNorm(interface_dim)
        # Cross attention with residual connection
        self.cross_MHA_write = nn.MultiheadAttention(embed_dim=interface_dim,
                                                    num_heads=self.num_heads,
                                                    kdim=latent_dim,
                                                    vdim=latent_dim,
                                                    batch_first=True)
        # Norm after the cross attention
        self.post_norm = nn.LayerNorm(interface_dim)
        # MLP with residual connection
        self.MLP = MLP(input_dim=interface_dim, 
                       hidden_dim=interface_dim, 
                       output_dim=interface_dim)

    def forward(self, latent_input, interface_input):
        # Norm before the cross attention
        interface_input_normed = self.pre_norm(interface_input)
        # Cross attention with residual connection
        interface_input = interface_input + self.cross_MHA_write(query=interface_input_normed, 
                                                                 key=latent_input, 
                                                                 value=latent_input)[0]
        # Norm after the cross attention
        interface_input_normed = self.post_norm(interface_input)
        # MLP with residual connection
        interface_input = interface_input + self.MLP(interface_input_normed)

        return interface_input
    

class RIN_block(nn.Module):
    def __init__(self, latent_dim, interface_dim, num_heads, num_compute_cycles):
        super().__init__()
        # Dimensions
        self.latent_dim = latent_dim
        self.interface_dim = interface_dim
        self.num_heads = num_heads
        self.num_compute_cycles = num_compute_cycles
        # Components
        self.read = Read(latent_dim, interface_dim, num_heads)
        self.compute = Compute(latent_dim, num_heads, num_compute_cycles)
        self.write = Write(latent_dim, interface_dim, num_heads)
        
    def forward(self, latent_input, interface_input):
        # Read
        latent_input = self.read(latent_input, interface_input)
        # Compute
        latent_input = self.compute(latent_input)
        # Write
        interface_input = self.write(latent_input, interface_input)
        
        return latent_input, interface_input

