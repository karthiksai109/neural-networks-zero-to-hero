# Cloud and Deployment Notes

## GitHub Repository

Repository: https://github.com/karthiksai109/neural-networks-zero-to-hero
Branch: main
Visibility: Public

## What This Repo Contains

Personal learning notes and code implementations following Andrej Karpathy's "Neural Networks: Zero to Hero" YouTube series. Every concept is broken down with real world examples and Telugu explanations for personal understanding.

Covers 8 videos from the series:
1. Micrograd (backpropagation from scratch)
2. Makemore Part 1 (bigram language model)
3. Makemore Part 2 (MLP)
4. Makemore Part 3 (activations, gradients, batchnorm)
5. Makemore Part 4 (backprop ninja)
6. Makemore Part 5 (WaveNet)
7. Building GPT from scratch
8. GPT Tokenizer

## Tech Stack

Python 3.10+
PyTorch
Jupyter Notebooks
matplotlib for visualizations

## Local Setup

```
git clone https://github.com/karthiksai109/neural-networks-zero-to-hero.git
cd neural-networks-zero-to-hero
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

## Cloud Options (Future)

Google Colab: Can run all notebooks directly by uploading or linking from GitHub
AWS SageMaker: For larger training jobs if needed later
Hugging Face Spaces: For deploying any demo models

## Notes

All notebooks are self contained and can run independently.
No GPU required for the exercises in this repo, CPU is enough.
If running on Colab, PyTorch comes pre-installed so skip the requirements step.
