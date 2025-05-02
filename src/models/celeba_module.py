from typing import Any, Dict, Tuple

import torch
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy

from src.models.utils import gamma_fn, noise_image

class CelebaLitModule(LightningModule):

    def __init__(self, 
                 net:torch.nn.Module, 
                 optimizer:torch.optim.Optimizer, 
                 scheduler:torch.optim.lr_scheduler, 
                 compile:bool,
                 cond_prob:float) -> None:
        """
        net: model to train
        optimizer: whatever optimizer
        scheduler: learning rate scheduler
        compile: whether to compile the model
        cond_prob: probability of conditioning the model. 
        """
        
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        self.net = net
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = torch.nn.MSELoss()

        # Tracking average loss:

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        # Tracking best so far validation loss:

        self.val_loss_best = MaxMetric()

        self.cond_prob = cond_prob

    def forward(self, x:torch.Tensor, z: torch.Tensor):
        """Perform a forward pass through the model `self.net`.

        :param x: A tensor of images.
        :param z: A tensor of latent codes (from the prev step!!).
        :return: A tensor of predicted epsilon, and a tensor of latent codes to bias the next step. (ep , z_last)
        """

        return self.net(x, z)
    
    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.val_loss.reset()
        self.val_loss_best.reset()
    
    def model_step(self, batch:torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Performing a single training step on a batch of data. 
        Our training step is much more complicated than the MNIST example. 
        The idea is as such: with probability p, we perform the "conditioned" training step, where we first feed the image and z = 0 to get an estimate for z_last. 
        Then we use this z_last *with stop gradients turned on* into the forward pass to get epsilon_pred. We then calculate loss on this.

        With probability 1-p, we perform the "unconditioned" training step, where we just use z = 0 and feed it into the forward pass to get epsilon_pred.

        But first we need to noise the image. We do this sampling time from a uniform distribution. on [0,1] and then applying the diffusion formula: x_t = sqrt(gamma_t) * x_0 + sqrt(1-gamma_t) * epsilon, where epsilon ~ N(0,1)
        """
        x_no_noise = batch
        batch_size = x_no_noise.shape[0]
        
        #t is the time sampled from U[0,1]
        t = torch.rand(batch_size, device=x_no_noise.device)
        
        # Noise the image using the utility function
        x_noised, epsilon = noise_image(x_no_noise, t)

        #get z_last
        z_last = None
        # Including this next bit simply for testing purposes. 
        # TODO: Remove this once we have a proper way to test the model. 
        p = self.cond_prob
        if torch.rand(1, device=x_no_noise.device) < p:
            #perform the conditioned step
            _, z_last = self.forward(x_noised, z_last)
            z_last.detach_()
            # Only want to detatch if z is not None.
        
        #perform the forward pass
        epsilon_pred, z_last = self.forward(x_noised, z_last)

        loss = self.criterion(epsilon_pred, epsilon)

        return loss, epsilon_pred, epsilon, z_last
    
    def training_step(self, batch:torch.Tensor, batch_idx:int) -> torch.Tensor:
        loss, _, _, _ = self.model_step(batch)
        self.train_loss.update(loss)
        self.log("train_loss", self.train_loss.compute(), prog_bar=True)
        return loss

    def on_train_epoch_end(self) -> None:
        self.train_loss.reset()

    def validation_step(self, batch:torch.Tensor, batch_idx:int) -> torch.Tensor:
        loss, _, _, _ = self.model_step(batch)
        self.val_loss.update(loss)
        self.log("val_loss", self.val_loss.compute(), prog_bar=True)
        return loss

    def on_validation_epoch_end(self) -> None:
        self.val_loss.reset()
        #TODO: write some diffusion sampling here

    # No test step needed.

    def test_step(self) -> None:
        pass

    def on_test_epoch_end(self) -> None:
        pass

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}

if __name__ == "__main__":
    _ = CelebaLitModule(None, None, None, None)
      

# TODO: Want to get hyperparameters running for celeba. 

