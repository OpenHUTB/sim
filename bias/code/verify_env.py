# -*- coding: utf-8 -*-
"""Quick health check for the thesis experiment environment."""
from __future__ import annotations

import importlib
import platform
import sys

print("Python:", sys.version.split()[0], "|", platform.platform())
print("Executable:", sys.executable)

packages = [
    ("torch", "PyTorch"),
    ("torchvision", "Torchvision"),
    ("numpy", "NumPy"),
    ("scipy", "SciPy"),
    ("sklearn", "scikit-learn"),
    ("pandas", "pandas"),
    ("matplotlib", "Matplotlib"),
    ("PIL", "Pillow"),
    ("tqdm", "tqdm"),
    ("yaml", "PyYAML"),
    ("pytest", "pytest"),
]
for module_name, display_name in packages:
    module = importlib.import_module(module_name)
    print(f"{display_name:<14} {getattr(module, '__version__', 'installed')}")

import torch
import torchvision

print("\nPyTorch build:", torch.__version__, "| torchvision:", torchvision.__version__)
print("CUDA compiled:", torch.version.cuda)
print("CUDA available on this build:", torch.cuda.is_available())
print("PyTorch device used in this initial environment: CPU")

# Minimal tensor/network smoke test: random initialization + forward pass only.
torch.manual_seed(0)
x = torch.randn(4, 3, 32, 32)
net = torch.nn.Sequential(
    torch.nn.Conv2d(3, 8, kernel_size=3, padding=1),
    torch.nn.ReLU(),
    torch.nn.AdaptiveAvgPool2d(1),
    torch.nn.Flatten(),
    torch.nn.Linear(8, 10),
)
net.eval()
with torch.no_grad():
    y = net(x)
    probs = torch.softmax(y, dim=1)
print("Smoke test input :", tuple(x.shape))
print("Smoke test output:", tuple(y.shape), "| probability row sums:", probs.sum(dim=1).tolist())
print("\nENVIRONMENT CHECK PASSED")
