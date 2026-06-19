# CIFAR-10 Image Classification with PyTorch CNN

This project implements a Convolutional Neural Network (CNN) in PyTorch to classify images from the CIFAR-10 dataset. The model achieves **~75.3% accuracy** on the test set.

## Dataset
The CIFAR-10 dataset consists of 60,000 32x32 color images across 10 classes (6,000 images per class):
* Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck

The data is split into 50,000 training images and 10,000 test images. PyTorch's `torchvision.datasets` is used to load and normalize the dataset.

## CNN Model Architecture
The network has three convolutional layers followed by two fully connected layers:

1. **Conv Layer 1**: 3 input channels (RGB) ──> 32 output channels (kernel 3x3, pad 1) + MaxPool (2x2, stride 2)
2. **Conv Layer 2**: 32 channels ──> 64 channels (kernel 3x3, pad 1) + MaxPool (2x2, stride 2)
3. **Conv Layer 3**: 64 channels ──> 128 channels (kernel 3x3, pad 1) + MaxPool (2x2, stride 2)
4. **FC Layer 1**: Flattened vector (2048) ──> 256 units (ReLU)
5. **FC Layer 2**: 256 units ──> 10 output classes (logits)

![CNN Architecture](assets/cnn_architecture.png)

## Training Setup
* **Loss**: Cross Entropy Loss
* **Optimizer**: Adam
* **Batch Size**: 64
* **Epochs**: 10

### Training Progress & Results
```text
epoch=1/10 & loss=1.3779
epoch=2/10 & loss=0.9368
epoch=3/10 & loss=0.7540
epoch=4/10 & loss=0.6244
epoch=5/10 & loss=0.5184
epoch=6/10 & loss=0.4332
epoch=7/10 & loss=0.3519
epoch=8/10 & loss=0.2780
epoch=9/10 & loss=0.2209
epoch=10/10 & loss=0.1743
```
* **Final Test Accuracy**: **75.31%**

## Setup and Running

1. **Install requirements:**
   ```bash
   pip install torch torchvision jupyter
   ```

2. **Launch the notebook:**
   ```bash
   jupyter notebook CNN_for_CIFAR10.ipynb
   ```
   *Note: The dataset will automatically download to the `./data` folder on the first run.*
