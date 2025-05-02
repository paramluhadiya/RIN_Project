import torch
import torch.nn as nn
from .RIN_block import RIN_block
from .MLP import MLP

# We will accept a interface input which is preconditioned. It will have shape (batch_size, seq_len, interface_dim)
# We will accept a latent input from the previous time step. It will have shape (batch_size, seq_len, latent_dim)
# We will initialize the initial latent, which is trainable. It will have shape (batch_size, seq_len, latent_dim)
# We will pass the interface and latent through a series of RIN blocks.
# We will return the latent and the interface after the last RIN block.

class Full_RIN_Circuit(nn.Module):
    def __init__(self, latent_dim=128, interface_dim=128, num_heads=4, num_compute_cycles=4, n_rin_blocks=4, latent_seq_length=100):
        super().__init__()
        self.latent_dim = latent_dim
        self.interface_dim = interface_dim
        self.num_heads = num_heads
        self.num_compute_cycles = num_compute_cycles
        self.n_rin_blocks = n_rin_blocks
        self.latent_seq_length = latent_seq_length
        # Initialize the initial latent as a trainable parameter
        # Shape: (1, seq_len, latent_dim) - will be broadcasted to (batch_size, seq_len, latent_dim)
        self.initial_latent = nn.Parameter(torch.zeros(1, latent_seq_length, latent_dim))
        nn.init.trunc_normal_(self.initial_latent, std=0.02)
        
        # Initialize MLP and LayerNorm for latent initialization
        self.latent_init_mlp = MLP(
            input_dim=latent_dim,
            hidden_dim=latent_dim,
            output_dim=latent_dim
        )
        self.latent_init_layer_norm = nn.LayerNorm(latent_dim)

        # Create sequence of RIN blocks
        self.rin_blocks = nn.ModuleList([
            RIN_block(latent_dim, interface_dim, num_heads, num_compute_cycles)
            for _ in range(n_rin_blocks)
        ])

    def forward(self, interface, prev_latent):
        """
        Forward pass of the Full RIN Circuit.
        
        Args:
            interface: Tensor of shape (batch_size, seq_len, interface_dim)
            prev_latent: Tensor of shape (batch_size, seq_len, latent_dim)
            
        Returns:
            Tuple of (latent, interface) after processing through all RIN blocks
        """
        # Initialize the latent state
        # Latent seq length is NOT INTERFACE SEQ LENGTH!!!!
        # Only need to expand initial latent to match batch size.
        # For future reference: be very careful with the shape of latents. ONLY BATCH SIZE IS THE SAME AS FOR INTERFACE.
        batch_size = interface.shape[0]
        initial_latent = self.initial_latent.expand(batch_size, -1, -1)
        
        # Compute initial latent state
        if prev_latent is None:
            latent_start = initial_latent
        else:
            latent_start = initial_latent + self.latent_init_layer_norm(
                prev_latent + self.latent_init_mlp(prev_latent)
            )
        
        # Process through RIN blocks
        for rin_block in self.rin_blocks:
            latent_start, interface = rin_block(latent_start, interface)
        
        return latent_start, interface
        
