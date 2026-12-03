# Image Classification: Normal NN (From Scratch) vs. PyTorch CNN

## Overview
This project documents an iterative image classification workflow on `64x64x3` images (~861 total samples), starting from a **Normal Neural Network built from scratch** and progressing to a **PyTorch Convolutional Neural Network (CNN)** to improve accuracy.

## Repository Structure
- `scratch_nn/` — Normal Neural Network implemented from scratch
- `pytorch_cnn/` — Convolutional Neural Network implemented in PyTorch
- `results/` — Saved accuracy/loss curves, comparison charts, and `comparison_summary.txt`

## Model Comparison
| Model | Train Accuracy | Test Accuracy |
| :--- | :---: | :---: |
| **Normal NN (From Scratch)** | **80.27%** | **66.00%** |
| **PyTorch CNN** | **93.98%** | **84.00%** |

> **Note on Reproducibility:** The metrics and plots in `results/` reflect a specific recorded training run. Because model weights and biases are initialized randomly and the weights from that run were not saved separately, subsequent runs may produce slightly different accuracy values and training curves.

## Key Changes & How Accuracy Improved
1. **Spatial Feature Extraction (Architecture):** Transitioned from a standard neural network to a PyTorch CNN with convolutional and pooling layers to better capture local visual patterns in images.
2. **Weight Initialization:** Used He initialization across both models.
3. **Learning Rate (`alpha`):** Tuned step sizes (`0.002` | `0.001`) for steady convergence without heavy oscillation.
4. **Regularization (`lambda` / Weight Decay):** Applied regularization (`0.5` | `0.0001`) to penalize large weights, reduce overfitting, and improve test generalization.
5. **Optimization & Gradient Descent:** Compared gradient descent updates during scratch training against mini-batch optimization using **Adam** in PyTorch.

## Results & Visualizations
- `results/comparison_summary.txt` — Summary of recorded accuracies, key changes, and hyperparameter settings
- `results/normal_nn_accuracies.png` & `results/normal_nn_curves.png` — Scratch Normal NN accuracy and training curves
- `results/pytorch_cnn_accuracies.png` & `results/pytorch_cnn_curves.png` — PyTorch CNN accuracy and training curves
