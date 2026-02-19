# Video 4: Makemore Part 3 - Activations, Gradients, and BatchNorm

Source: https://youtu.be/P6sfmUTpUmc

This video is about the internals of training. Why do some networks train well and others don't? It's all about how activations and gradients flow through the network.


## The Problem with Deep Networks

As you stack more layers, two things can go wrong:

1. Vanishing gradients: gradients get smaller and smaller as they flow backward. Early layers barely learn.
2. Exploding gradients: gradients get larger and larger. Training becomes unstable, loss goes to infinity.

Both happen because of repeated multiplication in the chain rule. If each layer multiplies the gradient by 0.9, after 50 layers: 0.9^50 = 0.005 (vanished). If each layer multiplies by 1.1: 1.1^50 = 117 (exploded).

Telugu analogy: Imagine a game of Chinese whispers (cheppudu game). If each person slightly reduces the volume (vanishing), by the 10th person nobody can hear. If each person slightly increases the volume (exploding), by the 10th person everyone's ears hurt.


## Activation Functions and Saturation

tanh outputs values between -1 and 1. When the input is very large (positive or negative), tanh outputs values very close to +1 or -1. This is called saturation.

Problem: when tanh is saturated, its gradient is nearly 0. So gradients can't flow through. The neuron is "dead" for that example.

```
tanh(100) = 0.9999... -> gradient = 1 - 0.9999^2 = ~0.0
tanh(0.5) = 0.46      -> gradient = 1 - 0.46^2 = 0.79
```

If many neurons are saturated, the network can't learn. This is the vanishing gradient problem in action.


## Visualizing Activations

Karpathy shows how to check if your network is healthy by looking at activation distributions.

Good: activations are spread out, roughly between -0.5 and 0.5. Not too many near -1 or +1.
Bad: activations are all clustered near -1 and +1 (saturated). Or all near 0 (not using the full range).

```python
# After forward pass, check hidden layer activations
h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
print(h.mean(), h.std())  # want mean near 0, std around 0.6
plt.hist(h.view(-1).tolist(), bins=50)
```

If std is too high (close to 1), neurons are saturated. If std is too low (close to 0), the layer isn't doing much useful work.


## Weight Initialization

The initial values of weights matter enormously.

If weights are too large, activations saturate immediately. If too small, activations are all near zero and the network is useless.

Bad initialization:
```python
W1 = torch.randn((6, 100))  # std = 1.0, too large for 6 inputs
```

The pre-activation (before tanh) will have std = sqrt(6) * 1.0 = 2.45. After tanh, most values will be near -1 or +1. Saturated.

Better initialization (Kaiming/He init):
```python
W1 = torch.randn((6, 100)) * (5/3) / (6**0.5)
```

The (5/3) factor accounts for tanh's gain, and dividing by sqrt(fan_in) keeps the variance stable.

General rule: scale initial weights by 1/sqrt(fan_in) where fan_in is the number of inputs to the layer.

For ReLU, use sqrt(2/fan_in) (He initialization).
For tanh, use sqrt(1/fan_in) (Xavier/Glorot initialization) or the gain-adjusted version.


## What is fan_in and fan_out?

fan_in = number of inputs to a layer (number of columns in the weight matrix that feeds into it)
fan_out = number of outputs from a layer

For a layer with weight matrix of shape (100, 200):
- fan_in = 100
- fan_out = 200

Proper initialization depends on fan_in to keep the variance of activations stable across layers.


## The Initialization Problem in Practice

Karpathy demonstrates: with bad initialization, the initial loss is much higher than expected.

For 27 classes, if the model is perfectly uncertain, it should assign probability 1/27 to each class. The loss should be -log(1/27) = 3.29.

If the initial loss is much higher (like 20+), the model is very confidently wrong at initialization. This means some logits are very large, creating extreme probabilities. This is a sign of bad weight initialization.

Fix: make the last layer's weights and biases very small (or zero for biases):
```python
W2 = torch.randn((100, 27)) * 0.01
b2 = torch.zeros(27)
```

This makes initial logits near zero, so initial probabilities are near uniform (1/27).


## Batch Normalization (BatchNorm)

The most important technique in this video. Published by Ioffe and Szegedy in 2015.

Idea: normalize the activations of each layer to have mean=0 and std=1, then let the network learn to scale and shift them.

```python
# Before activation function
hpreact = emb.view(-1, 6) @ W1 + b1  # pre-activation

# Batch normalization
hmean = hpreact.mean(dim=0, keepdim=True)
hstd = hpreact.std(dim=0, keepdim=True)
hpreact_norm = (hpreact - hmean) / (hstd + 1e-5)

# Learnable scale (gamma) and shift (beta)
hpreact_final = bngain * hpreact_norm + bnbias

# Now apply activation
h = torch.tanh(hpreact_final)
```

Where bngain and bnbias are learnable parameters initialized to 1 and 0 respectively.

The 1e-5 is for numerical stability (avoid division by zero).


## Why Does BatchNorm Work?

1. It prevents activations from becoming too large or too small
2. It reduces the sensitivity to weight initialization (even bad init works okay)
3. It acts as a slight regularizer (because batch statistics are noisy)
4. It makes the loss landscape smoother, allowing higher learning rates

Telugu analogy: Imagine each layer is a student in a relay race. Without BatchNorm, if one student runs too fast or too slow, the whole team is messed up. BatchNorm is like a coach at each handoff point who normalizes the speed, making sure each student starts at a reasonable pace regardless of what the previous student did.


## BatchNorm: Training vs Inference

During training: use the mean and std of the current mini-batch.
During inference: use the running mean and std computed during training.

Why? At inference time, you might have a single example (batch size 1). Computing mean and std of 1 example is meaningless.

```python
# During training, maintain running statistics
with torch.no_grad():
    bnmean_running = 0.999 * bnmean_running + 0.001 * hmean
    bnstd_running = 0.999 * bnstd_running + 0.001 * hstd
```

This is an exponential moving average. It slowly tracks the batch statistics over the course of training.

At inference:
```python
hpreact_norm = (hpreact - bnmean_running) / (bnstd_running + 1e-5)
```

This train/test discrepancy is a common source of bugs. Always remember to switch your model to eval mode.


## BatchNorm Placement

Where to put BatchNorm in the network:

```
Linear -> BatchNorm -> Activation -> Linear -> BatchNorm -> Activation -> ...
```

BatchNorm goes BEFORE the activation function, AFTER the linear layer.

Note: when using BatchNorm, the bias in the linear layer is redundant (BatchNorm's beta parameter does the same thing). So you can remove it:

```python
# Instead of:
h = x @ W + b  # bias is useless here
h = batchnorm(h)

# Do:
h = x @ W  # no bias needed
h = batchnorm(h)
```


## Gradient Flow Analysis

Karpathy shows how to check gradient health:

```python
# After backward pass, check gradient distributions
for p in parameters:
    print(p.shape, p.grad.mean(), p.grad.std(), 
          (p.grad.abs() > 0.01).float().mean())  # fraction of "active" gradients
```

Healthy signs:
- Gradient mean near 0
- Gradient std not too large or too small
- Most gradients are non-zero (active)

Unhealthy signs:
- Many gradients exactly 0 (dead neurons, saturated activations)
- Gradient std varies wildly across layers
- Gradient std decreases dramatically in earlier layers (vanishing)


## The grad/data Ratio

A useful diagnostic: for each parameter, compute |gradient| / |data|.

This tells you how much the parameter is changing relative to its current value.

If the ratio is too high (>0.01), updates are too aggressive.
If the ratio is too low (<0.0001), the parameter is barely learning.

Ideally, all parameters should have similar ratios, meaning they're all learning at roughly the same rate.


## Activation Statistics Through Layers

For a healthy deep network, as you go through layers:
- Activation mean should stay near 0
- Activation std should stay near a consistent value (not shrinking or growing)
- Gradient std should also stay consistent across layers

If activation std shrinks layer by layer: vanishing activations (and gradients).
If activation std grows layer by layer: exploding activations.

BatchNorm fixes this by explicitly normalizing at each layer.


## Dead Neurons

A neuron is "dead" if its activation is always in the saturated region (for tanh: always near -1 or +1) or always zero (for ReLU: input is always negative).

Dead neurons contribute nothing to learning. They waste capacity.

With ReLU, if a neuron's bias becomes very negative, the input to ReLU is always negative, output is always 0, gradient is always 0. The neuron can never recover. This is the "dying ReLU" problem.

Solutions:
- Leaky ReLU: instead of 0 for negative inputs, use a small slope (0.01x)
- Proper initialization
- BatchNorm
- Lower learning rate


## Key Takeaways from Video 4

1. Deep networks suffer from vanishing/exploding gradients
2. Weight initialization is critical: scale by 1/sqrt(fan_in)
3. Saturated activations kill gradient flow
4. BatchNorm normalizes activations to prevent these problems
5. BatchNorm has different behavior in training vs inference (running statistics)
6. Always check activation and gradient distributions during training
7. Initial loss should be close to -log(1/num_classes) for uniform predictions
8. Dead neurons waste model capacity

## Terms You Must Know Cold

- Vanishing gradients: gradients shrink to ~0 in early layers
- Exploding gradients: gradients grow to huge values
- Saturation: activation function output is near its extreme values, gradient near 0
- Weight initialization: how you set initial parameter values (Kaiming, Xavier, etc.)
- fan_in / fan_out: number of inputs/outputs of a layer
- Batch Normalization: normalize activations to mean=0, std=1, then scale and shift
- Running mean/std: exponential moving average of batch statistics for inference
- Gamma (gain) and Beta (bias): learnable parameters in BatchNorm
- Dead neuron: neuron that always outputs 0 or saturated value
- Dying ReLU: ReLU neuron stuck at 0 permanently
- Leaky ReLU: ReLU variant that allows small negative outputs
- Activation distribution: histogram of neuron outputs across a batch
- Gradient distribution: histogram of parameter gradients
