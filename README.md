# Image Classification: Normal NN (From Scratch) vs. PyTorch CNN

## Overview
This project starts with a **Normal Neural Network implemented from scratch** and progresses to a **PyTorch Convolutional Neural Network (CNN)** to improve image classification accuracy on `32x32x3` images (~861 total samples).

## Model Comparison
| Model | Train Accuracy | Test Accuracy |
| :--- | :---: | :---: |
| **Normal NN (From Scratch)** | **80.27%** | **66.00%** |
| **PyTorch CNN** | **93.98%** | **84.00%** |

## Key Changes & How Accuracy Improved
- **Architecture:** Moved from a standard from-scratch neural network to a PyTorch CNN with convolutional and pooling layers to capture spatial image features.
- **Initialization:** Used He initialization for both models.
- **Learning Rate (`alpha`):** Tuned step size (`0.002` | `0.001`) for steady convergence without oscillation.
- **Regularization (`lambda` / weight decay):** Adjusted regularization (`0.5` | `0.0001`) to penalize large weights, control overfitting, and improve generalization.
- **Optimization:** Compared gradient descent dynamics in scratch training against mini-batch optimization with **Adam** in PyTorch.

## Results & Visualizations
- `results/comparison_summary.txt` — Full summary of metrics and hyperparameter settings.
- `results/normal_nn_accuracies.png` & `results/normal_nn_curves.png` — Scratch Normal NN training metrics.
- `results/pytorch_cnn_accuracies.png` & `results/pytorch_cnn_curves.png` — PyTorch CNN training metrics.
-
