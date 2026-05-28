# CBAM U-Net Feature-Level Fusion for Plantar Pressure Prediction

This repository provides the PyTorch implementation of a multimodal feature-level fusion CBAM U-Net for sparse-to-dense plantar pressure reconstruction.

The proposed framework integrates:

* Plantar geometry images
* Sparse anatomical landmark maps

using a dual-encoder U-Net architecture with:

* feature-level fusion
* CBAM attention modules
* multimodal latent feature integration

The model reconstructs dense plantar pressure distributions from sparse biomechanical inputs and was evaluated using five-fold cross-validation on plantar pressure datasets collected from healthy participants.

## Features

* Dual-encoder feature-level fusion architecture
* CBAM channel and spatial attention
* Sparse-to-dense plantar pressure reconstruction
* Five-fold cross-validation training
* Automatic validation prediction export
* PyTorch + CUDA implementation

## Input Modalities

* Foot plantar geometry image (mask / shape image)
* Sparse landmark pressure map

## Output

* Dense 64×64 plantar pressure distribution map

## Framework

* PyTorch
* CUDA acceleration
* Mixed precision training
* Adam optimizer
* U-Net encoder-decoder architecture

CBAM U-Net Feature-Level Fusion for Plantar Pressure Prediction
---------------------------------------------------------------

PyTorch implementation of a multimodal dual-encoder CBAM-enhanced
U-Net for sparse-to-dense plantar pressure reconstruction.

This framework integrates:
1. Plantar geometry images (mask/shape input)
2. Sparse landmark pressure maps

using feature-level fusion with CBAM attention modules to predict
dense plantar pressure distributions.

---

## Directory Structure

Expected dataset structure:

Where:
SCAN : plantar geometry / foot mask images
F16  : sparse landmark images (16 landmarks)
FP   : ground-truth plantar pressure maps

---

## Input / Output

Input A:
Plantar geometry image
Shape: (1, 64, 64)

Input B:
Sparse landmark image
Shape: (1, 64, 64)

Output:
Predicted plantar pressure map
Shape: (1, 64, 64)

---

## Training

Five-fold cross-validation is used.

Training settings:
- Batch size: 64
- Epochs: 51
- Optimizer: Adam
- Learning rate: 2e-4
- Weight decay: 1e-5
- Mixed precision training enabled

Loss function:
Total Loss =
L1 Loss
+ SUM consistency loss
+ Total Variation loss

---

## Run Training

python Unet_CBAM_Feature.py

---

## Outputs

The script automatically:
- trains the model
- validates each fold
- saves training logs
- exports prediction PNG images
- saves trained model weights

Results are stored in:

Result_MASK16/

---

## Requirements

Python >= 3.9

Recommended packages:
torch
torchvision
numpy
opencv-python

---

## Author

Chongguang Wang
The University of Queensland

