# GPT-2 from Scratch in PyTorch

This repository contains my educational implementation of **GPT-2 from scratch in PyTorch**.

I built this project as part of my learning process to better understand how transformer-based language models work internally. The goal was not just to run an existing model, but to implement the main GPT-2 components manually and understand what happens at each stage of the pipeline.

## What I implemented

In this project, I implemented:

- token embeddings
- positional embeddings
- multi-head self-attention with causal masking
- transformer blocks
- residual connections
- custom LayerNorm
- custom GELU activation
- feed-forward network
- autoregressive text generation
- top-k sampling
- temperature scaling
- loading pretrained GPT-2 weights from original checkpoints

## Project goal

The main purpose of this project was educational.

I wanted to understand:

- how text is converted into token IDs
- how embeddings are formed
- how self-attention works mathematically and in code
- how causal masking prevents the model from seeing future tokens
- how transformer blocks are built from attention, normalization, feed-forward layers, and residual connections
- how pretrained weights can be loaded into a custom PyTorch implementation
- how text generation works step by step

## Supported GPT-2 sizes

The implementation supports loading GPT-2 configurations for:

- 124M
- 355M
- 774M
- 1558M

## Project structure

```text
config.py
model.py
generate.py
load_weights.py
main.py