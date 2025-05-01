import einops as ep
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from glob import glob


class JPGFolderDataset(Dataset):
    """
    Custom Dataset to load all .jpg images from a given folder (no class labels).
    """

    def __init__(self, folder_path, transform=None):
        self.image_paths = sorted(glob(os.path.join(folder_path, "*.jpg")))
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image


def get_image_loader(folder_path, batch_size, shuffle=True, num_workers=0, image_size=224):
    """
    Returns a DataLoader for all .jpg images in the given folder.

    Args:
        folder_path (str): Path to the folder containing .jpg images.
        batch_size (int): Batch size for DataLoader.
        shuffle (bool): Whether to shuffle the data.
        num_workers (int): Number of subprocesses for data loading.
        image_size (int): Size to which images will be resized.

    Returns:
        DataLoader: PyTorch DataLoader yielding batches of images.
    """
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )
    dataset = JPGFolderDataset(folder_path, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return loader


class PatchEmbedWithPosition(nn.Module):
    def __init__(
        self,
        in_channels: int,
        img_size: int,
        patch_size: int,
        dim_interface: int
    ):
        super().__init__()
        # Got gpt to write this bit. It seems to be more happy when img_size is a tuple, but class can also just accept an int.
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        H, W = img_size
        P = patch_size
        assert H % P == 0 and W % P == 0, "Image dims must be divisible by patch size"
        num_patches = (H // P) * (W // P)
        #num_patches is also the sequence length for interface tokens.
        # patch projection
        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=dim_interface,
            kernel_size=P,
            stride=P
        )

        # positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, dim_interface))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # layer norm over the feature dimension
        self.norm = nn.LayerNorm(dim_interface)

    def forward(self, x: torch.Tensor):
        """
        x: (B, c, H, W)
        returns: (B, num_patches, dim_interface)
        """
        # extract patches → (B, D, H/P, W/P)
        x = self.proj(x)

        # flatten & transpose → (B, num_patches, D)
        x = ep.rearrange(x , 'b c h w -> b (h w) c')

        # add pos embed + normalize
        x = self.norm(x + self.pos_embed)

        return x

# # example usage
# if __name__ == "__main__":
#     B, c, H, W = 2, 3, 32, 32
#     patch_size = 8
#     dim_interface = 64

#     model = PatchEmbedWithPosition(
#         in_channels=c,
#         img_size=(H, W),
#         patch_size=patch_size,
#         dim_interface=dim_interface
#     )
#     img = torch.randn(B, c, H, W)
#     out = model(img)
#     print(out.shape)  # torch.Size([2, 16, 64])


# if __name__ == "__main__":
#     # Example usage
#     folder_path = "/Users/paramluhadiya/Documents/LIGO WORK TRIAL/RIN_Project/data/img_align_caleba/img_align_celeba"
#     batch_size = 4
#     image_loader = get_image_loader(folder_path, batch_size)

#     for images in image_loader:
#         print(images.shape)  # Should print torch.Size([batch_size, 3, image_size, image_size])
#         break
