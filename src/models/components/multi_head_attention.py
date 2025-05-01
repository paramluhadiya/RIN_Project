import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module that allows for parallel attention computations.
    
    Args:
        embed_dim (int): Dimensionality of the input embeddings
        num_heads (int): Number of attention heads
        dropout (float): Dropout probability (default: 0.1)
        bias (bool): If True, use bias in linear layers (default: True)
    """
    def __init__(self, embed_dim, num_heads, bias=True):
        super().__init__()
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = math.sqrt(self.head_dim)
        
        # Linear layers for Q, K, V projections
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None):
        """
        Forward pass of multi-head attention.
        
        Args:
            query: Query tensor of shape (batch_size, query_len, embed_dim)
            key: Key tensor of shape (batch_size, key_len, embed_dim)
            value: Value tensor of shape (batch_size, value_len, embed_dim)
            attn_mask: Optional attention mask of shape (query_len, key_len) or (batch_size, num_heads, query_len, key_len)
            key_padding_mask: Optional mask for padded keys of shape (batch_size, key_len)
            
        Returns:
            output: Attention output of shape (batch_size, query_len, embed_dim)
            attention_weights: Attention weights of shape (batch_size, num_heads, query_len, key_len)
        """
        batch_size, query_len, _ = query.shape
        _, key_len, _ = key.shape
        
        # Linear projections and reshape for multi-head attention
        q = self.q_proj(query).reshape(batch_size, query_len, self.num_heads, self.head_dim)
        k = self.k_proj(key).reshape(batch_size, key_len, self.num_heads, self.head_dim)
        v = self.v_proj(value).reshape(batch_size, key_len, self.num_heads, self.head_dim)
        
        # Transpose for attention computation
        q = q.transpose(1, 2)  # (batch_size, num_heads, query_len, head_dim)
        k = k.transpose(1, 2)  # (batch_size, num_heads, key_len, head_dim)
        v = v.transpose(1, 2)  # (batch_size, num_heads, value_len, head_dim)
        
        # Compute attention scores
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        
        # Apply attention mask if provided
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            attn_weights = attn_weights.masked_fill(attn_mask == 0, float('-inf'))
        
        # Apply key padding mask if provided
        if key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf')
            )
        
        # Apply softmax
        attn_weights = torch.softmax(attn_weights, dim=-1)
        
        # Compute output
        output = torch.matmul(attn_weights, v)
        
        # Reshape and apply output projection
        output = output.transpose(1, 2).contiguous().view(batch_size, query_len, self.embed_dim)
        output = self.out_proj(output)
        
        return output, attn_weights

    def extra_repr(self) -> str:
        """Returns a string with extra information about the module."""
        return f'embed_dim={self.embed_dim}, num_heads={self.num_heads}, head_dim={self.head_dim}' 
    
