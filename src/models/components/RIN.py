"""
This file implements the RIN model. 

It calls on the tokenizer from the input_processing_block.py file

It calls on the Full_RIN_Circuit from the Full_RIN_Circuit.py file

It calls on the decoder from the readout_block.py file

The input is two tensors: (image, latent) aka (x, z)

The output is a tensor of epsilon, and a tensor of latent codes to bias the next step. (ep , z_last)
"""

import torch
from torch import nn
from .Input_processing_block import PatchEmbedWithPosition
from .Full_RIN_Circuit import Full_RIN_Circuit
from .Readout_block import ReadoutBlock


class RIN(nn.Module):
    def __init__(self, latent_dim=128, interface_dim=128, num_heads=4, num_compute_cycles=4, n_rin_blocks=4, latent_seq_length=100, img_size=224, patch_size=16, hidden_dim=512):
        super().__init__()
        # This should ideally be all of the parameters of the entire model.
        self.latent_dim = latent_dim
        self.interface_dim = interface_dim
        self.num_heads = num_heads
        self.num_compute_cycles = num_compute_cycles
        self.n_rin_blocks = n_rin_blocks
        self.latent_seq_length = latent_seq_length
        self.interface_seq_length = (img_size // patch_size) ** 2 # As discussed in input_processing_block.py, laten seq length is simply the number of patches in the image.
        self.img_size = img_size
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim

        self.input_processing_block = PatchEmbedWithPosition(
            in_channels=3,
            img_size=self.img_size,
            patch_size=self.patch_size,
            dim_interface=self.interface_dim
        )
        self.full_rin_circuit = Full_RIN_Circuit(
            latent_dim=self.latent_dim,
            interface_dim=self.interface_dim,
            num_heads=self.num_heads,
            num_compute_cycles=self.num_compute_cycles,
            n_rin_blocks=self.n_rin_blocks,
            latent_seq_length=self.latent_seq_length
        )
        self.readout_block = ReadoutBlock(
            interface_dim=self.interface_dim,
            img_size=self.img_size,
            patch_size=self.patch_size,
            out_channels=3,
            hidden_dim=self.hidden_dim
        )

    def forward(self, x, z):
        x = self.input_processing_block(x)
        z, x = self.full_rin_circuit(x, z)
        ep = self.readout_block(x)
        return ep, z




