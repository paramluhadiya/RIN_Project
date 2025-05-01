import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from glob import glob
import torch
import timm

model = timm.create_model("vit_base_patch16_224", pretrained=True)
model.eval()


@torch.no_grad()
def get_vit_tokens(images):
    """
    Extract patch + CLS tokens from a batch of images using pretrained ViT.
    Args:
        images (Tensor): shape (B, 3, 224, 224)
    Returns:
        tokens (Tensor): shape (B, 197, 768)
    """
    tokens = model.forward_features(images)  # includes [CLS] + patch tokens
    return tokens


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


if __name__ == "__main__":
    # Example usage
    folder_path = "/Users/paramluhadiya/Documents/LIGO WORK TRIAL/RIN_Project/data/img_align_caleba/img_align_celeba"
    batch_size = 4
    image_loader = get_image_loader(folder_path, batch_size)

    for images in image_loader:
        tokens = get_vit_tokens(images)
        print(tokens.shape)
        break