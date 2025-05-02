import torch

def gamma_fn(t: torch.Tensor) -> torch.Tensor:
    """
    Compute the gamma function for diffusion process.
    
    Args:
        t: Time tensor, should be in range [0, 1]
        
    Returns:
        gamma_t: The gamma value at time t
    """
    return (torch.cos(t * torch.pi / 2))**2

def noise_image(x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Add noise to an image according to the diffusion process.
    
    Args:
        x: Input image tensor of shape (batch_size, channels, height, width)
        t: Time tensor of shape (batch_size,) in range [0, 1]
        
    Returns:
        tuple containing:
            - x_noised: The noised image
            - epsilon: The noise that was added
    """
    # Sample noise from standard normal distribution
    epsilon = torch.randn_like(x) #CHECK: do we always sample from N(0,1)? Do we ever need to sample from N(0,sigma^2)??
    
    # Compute gamma at time t
    gamma_t = gamma_fn(t)
    
    # Reshape gamma_t for broadcasting
    gamma_t = gamma_t.view(-1, 1, 1, 1)
    
    # Apply the diffusion formula: x_t = sqrt(gamma_t) * x_0 + sqrt(1-gamma_t) * epsilon
    x_noised = torch.sqrt(gamma_t) * x + torch.sqrt(1 - gamma_t) * epsilon
    
    return x_noised, epsilon

