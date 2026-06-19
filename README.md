# CIFAR-10 Image Classification using PyTorch CNN

A deep learning project implementing a Convolutional Neural Network (CNN) in PyTorch to classify images from the classic CIFAR-10 dataset. The model achieves **~75.3% accuracy** on the test dataset.

---

## 📌 Project Overview

The CIFAR-10 dataset consists of 60,000 32x32 color images in 10 classes, with 6,000 images per class. There are 50,000 training images and 10,000 test images.

This project implements a complete deep learning pipeline:
1. **Data Pipeline**: Download, transform (normalize and convert to tensors), and load the dataset using PyTorch `DataLoaders` with batching.
2. **Model Architecture**: A custom 3-layer Convolutional Neural Network (CNN) built with `torch.nn`.
3. **Training**: Optimization using the Adam optimizer and Cross Entropy Loss over 10 epochs.
4. **Evaluation**: Testing model performance on unseen data to obtain accuracy.

---

## 📐 CNN Model Architecture

The model is structured with three convolutional blocks (each containing Convolution, ReLU activation, and Max Pooling) followed by a flattening step and two fully connected (Linear) layers.

### Visual Architecture Diagram
Below is the architectural diagram of our network showing the dimensions and channel sizes:

![CNN Architecture](assets/cnn_architecture.png)

### Model Flow (Mermaid Diagram)

```mermaid
graph TD
    Input[Input Image <br> 3 x 32 x 32] --> Conv1[Conv2D: 32 filters, 3x3, pad=1]
    Conv1 --> ReLU1[ReLU]
    ReLU1 --> MaxPool1[MaxPool2D: 2x2, stride=2]
    MaxPool1 --> Block1[Feature Maps: 32 x 16 x 16]
    
    Block1 --> Conv2[Conv2D: 64 filters, 3x3, pad=1]
    Conv2 --> ReLU2[ReLU]
    ReLU2 --> MaxPool2[MaxPool2D: 2x2, stride=2]
    MaxPool2 --> Block2[Feature Maps: 64 x 8 x 8]
    
    Block2 --> Conv3[Conv2D: 128 filters, 3x3, pad=1]
    Conv3 --> ReLU3[ReLU]
    ReLU3 --> MaxPool3[MaxPool2D: 2x2, stride=2]
    MaxPool3 --> Block3[Feature Maps: 128 x 4 x 4]
    
    Block3 --> Flatten[Flatten Tensor <br> size: 2048]
    Flatten --> FC1[Linear / Dense Layer <br> 2048 -> 256]
    FC1 --> ReLU4[ReLU]
    ReLU4 --> FC2[Linear / Dense Layer <br> 256 -> 10]
    FC2 --> Output[Class Scores / Logits <br> size: 10]
```

### Layer Dimensions & Mathematics

| Layer Type | Input Shape | Hyperparameters | Output Shape | Activation |
| :--- | :--- | :--- | :--- | :--- |
| **Input Image** | `(3, 32, 32)` | RGB color images | `(3, 32, 32)` | None |
| **Conv Block 1** | `(3, 32, 32)` | Out channels: 32, Kernel: 3x3, Padding: 1, MaxPool: 2x2, Stride: 2 | `(32, 16, 16)` | ReLU |
| **Conv Block 2** | `(3, 16, 16)` | Out channels: 64, Kernel: 3x3, Padding: 1, MaxPool: 2x2, Stride: 2 | `(64, 8, 8)` | ReLU |
| **Conv Block 3** | `(64, 8, 8)` | Out channels: 128, Kernel: 3x3, Padding: 1, MaxPool: 2x2, Stride: 2 | `(128, 4, 4)` | ReLU |
| **Flatten** | `(128, 4, 4)` | Reshape / View | `(2048)` | None |
| **Fully Connected 1** | `(2048)` | In: 2048, Out: 256 | `(256)` | ReLU |
| **Fully Connected 2** | `(256)` | In: 256, Out: 10 (classes) | `(10)` | None (CrossEntropyLoss) |

---

## 🛠️ Code Structure

### Model Definition (`CNN`)
```python
import torch.nn as nn

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(in_features=4 * 4 * 128, out_features=256),
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=10),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)  # flattening
        x = self.fc_layers(x)
        return x
```

### Training Loop Hyperparameters
* **Loss Function**: Cross Entropy Loss (`nn.CrossEntropyLoss`)
* **Optimizer**: Adam Optimizer (`optim.Adam`)
* **Batch Size**: 64
* **Epochs**: 10

---

## 📈 Results

The training progress over 10 epochs demonstrates solid convergence:

```text
epoch=1/10 & loss=1.3748
epoch=2/10 & loss=0.9334
epoch=3/10 & loss=0.7377
epoch=4/10 & loss=0.6047
epoch=5/10 & loss=0.4975
epoch=6/10 & loss=0.4010
epoch=7/10 & loss=0.3171
epoch=8/10 & loss=0.2431
epoch=9/10 & loss=0.1769
epoch=10/10 & loss=0.1458
```

**Final Test Accuracy**: **`75.31%`**

---

## 🚀 How to Run Locally

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd CIFAR10
```

### 2. Set Up Virtual Environment & Dependencies
Ensure you have Python 3.8+ installed. It is highly recommended to run this inside a virtual environment:
```bash
python -m venv venv
venv\Scripts\activate      # On Windows
source venv/bin/activate   # On Linux/macOS
```

Install standard PyTorch, Torchvision, and Jupyter:
```bash
pip install torch torchvision jupyter
```

### 3. Run the Notebook
Launch Jupyter Notebook or open the workspace in VS Code/Antigravity IDE:
```bash
jupyter notebook CNN_for_CIFAR10.ipynb
```
Execute all cells to download the data, train the model, and see results.

---

## 🏷️ License
This project is open-source and available under the [MIT License](LICENSE).
