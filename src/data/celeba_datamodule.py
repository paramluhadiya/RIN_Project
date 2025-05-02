# This is a datamodule for the Celeba dataset.
# We want to load the images and apply the same transformations as the Input_processing_block. However, we want to format in a way that Lighning like.

from typing import Any, Dict, Optional, Tuple

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from src.models.components.Input_processing_block import JPGFolderDataset


class CelebADataModule(LightningDataModule):
    """LightningDataModule for the CelebA dataset."""

    def __init__(
        self,
        data_dir: str = "data/",
        train_val_test_split: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False,
        image_size: int = 224,
    ) -> None:
        """Initialize CelebA DataModule."""
        super().__init__()

        self.save_hyperparameters(logger=False)

        self.transforms = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

        self.data_dir = data_dir
        self.train_val_test_split = train_val_test_split

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

        self.batch_size_per_device = batch_size

    def prepare_data(self) -> None:
        """No need to download data as we're using local CelebA dataset."""
        pass

    def setup(self, stage: Optional[str] = None) -> None:
        """Load and split the dataset."""
        print("entering setup")
        print("data dir: ", self.data_dir)
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        if not self.data_train and not self.data_val and not self.data_test:
            dataset = JPGFolderDataset(self.hparams.data_dir, transform=self.transforms)
            
            dataset_size = len(dataset)
            print("Dataset size: ", dataset_size)
            train_size = int(dataset_size * self.train_val_test_split[0])
            val_size = int(dataset_size * self.train_val_test_split[1])
            test_size = dataset_size - train_size - val_size
            
            self.data_train, self.data_val, self.data_test = random_split(
                dataset=dataset,
                lengths=[train_size, val_size, test_size],
                generator=torch.Generator().manual_seed(42),
            )
            print("random split done")
            print("len(data_train): ", len(self.data_train))
            print("len(data_val): ", len(self.data_val))
            print("len(data_test): ", len(self.data_test))

    def train_dataloader(self) -> DataLoader[Any]:
        """Return training dataloader."""
        print("Training dataset size: ", len(self.data_train))
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Return validation dataloader."""
        print("Validation dataset size: ", len(self.data_val))
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Return test dataloader."""
        print("Test dataset size: ", len(self.data_test))
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Clean up after training/validation/testing."""
        pass

    def state_dict(self) -> Dict[Any, Any]:
        """Return datamodule state for checkpointing."""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load datamodule state from checkpoint."""
        pass


if __name__ == "__main__":
    _ = CelebADataModule()


