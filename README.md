# Rin Project
This was the first ML project that I worked on during a work trial with Ligo Biosciences (ligo.bio). I implemented this paper (https://arxiv.org/abs/2212.11972) and trained a diffusion network on the celeba dataset. 

## Project structure

This experiment uses the lightning-hydra template. The model, datamodule and components can be found in src. The configs and tests can be found in their respective folders. 

## What is this project about?

The RIN paper discusses a new method for image generation by creating an architecture which decouples computation from the dimensionality of the data. This is done by maintaining two streams of information in the model: the data stream and the latent stream. All self attention layers operate on the latent stream, which can be seen as a compressed, semantic space. Cross attention layers are used to read and write to the data layer, which is the final input/output layer. Furthermore, the sequential nature of diffusion can be leveraged by feeding previous time step latents into the model, which gives the model a warm start. The idea is that the semantic rich latent stream from the previous timestep can give a strong context to the current timestep.  
