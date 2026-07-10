# FashionMNIST Classification with PyTorch

This project explores various neural network architectures to classify fashion items from the FashionMNIST dataset using PyTorch.

## Project Overview
The goal is to compare the performance of three different model architectures:
1.  **Model 0 (Baseline):** A simple linear model with two hidden layers.
2.  **Model 1:** A linear model incorporating non-linear activation functions (ReLU).
3.  **Model 2 (CNN):** A Convolutional Neural Network consisting of two convolutional blocks and a classifier head.

## Dataset
- **Source:** `torchvision.datasets.FashionMNIST` 
- **Input:** 28x28 grayscale images of 10 fashion categories.
- **Size:** 60,000 training samples and 10,000 test samples.

## Key Components
- **Data Loading:** Uses `torch.utils.data.DataLoader` with a batch size of 32.
- **Training Loop:** Custom functions for training and testing steps, including progress tracking with `tqdm`.
- **Optimization:** Stochastic Gradient Descent (SGD) with a learning rate of 0.1.
- **Loss Function:** `nn.CrossEntropyLoss`.

## Model Architectures

### FashionMNISTModelV0 (Linear)
- `Flatten` -> `Linear(784, 10)` -> `Linear(10, 10)`

### FashionMNISTV1 (Linear + ReLU)
- `Flatten` -> `Linear(784, 10)` -> `ReLU` -> `Linear(10, 10)` -> `ReLU`

### FashionMNISTModelV2 (CNN)
- **Conv Block 1:** `Conv2d` -> `ReLU` -> `Conv2d` -> `ReLU` -> `MaxPool2d`
- **Conv Block 2:** `Conv2d` -> `ReLU` -> `Conv2d` -> `ReLU` -> `MaxPool2d`
- **Classifier:** `Flatten` -> `Linear` outputting 10 classes.

## Results Comparison

| Model | Test Loss | Test Accuracy |
| :--- | :--- | :--- |
| **Model 0 (Baseline)** | 0.4766 | 83.43% |
| **Model 1 (Non-linear)** | 0.6850 | 75.02% |
| **Model 2 (CNN)** | 0.3183 | 88.52% |

## Summary of Findings
- **CNN Superiority:** The Convolutional Neural Network (`Model 2`) significantly outperformed the linear models, achieving the highest accuracy and lowest loss.
- **Linear vs. Non-linear:** Interestingly, the simple linear baseline (`Model 0`) performed better than the ReLU-augmented linear model (`Model 1`) in this specific 3-epoch setup, likely due to model depth and hidden unit constraints.

## Requirements
- Python 3.x
- PyTorch
- Torchvision
- Matplotlib / Seaborn
- Pandas
