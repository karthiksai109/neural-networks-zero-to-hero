# Video 5: Makemore Part 4 - Becoming a Backprop Ninja

Source: https://youtu.be/q8SA3rM6ckI

This video is about manually implementing backpropagation through every operation in the MLP. No autograd, no .backward(). You derive and code every gradient by hand. This builds deep intuition for how gradients flow.


## Why Do This Manually?

PyTorch's autograd handles backprop automatically. So why bother doing it by hand?

1. Debugging: when something goes wrong, you need to understand what's happening under the hood
2. Custom operations: sometimes you need gradients for operations PyTorch doesn't support
3. Efficiency: manual backprop can be fused and optimized (like flash attention)
4. Interviews: companies ask about this
5. Deep understanding: you can't truly understand neural networks without understanding gradient flow

Telugu analogy: You can drive a car without knowing how the engine works. But if the car breaks down on a highway between Hyderabad and Vijayawada, you're stuck unless you understand the basics. Same with neural networks.


## The Forward Pass We're Differentiating

```python
emb = C[Xb]                              # (B, T, C_dim)
embcat = emb.view(emb.shape[0], -1)       # (B, T*C_dim)
hprebn = embcat @ W1 + b1                 # (B, n_hidden)

# BatchNorm
bnmeani = hprebn.mean(0, keepdim=True)    # (1, n_hidden)
bndiff = hprebn - bnmeani                 # (B, n_hidden)
bndiff2 = bndiff**2                       # (B, n_hidden)
bnvar = (1/(n-1)) * bndiff2.sum(0, keepdim=True)  # (1, n_hidden)
bnvar_inv = (bnvar + 1e-5)**(-0.5)        # (1, n_hidden)
bnraw = bndiff * bnvar_inv                # (B, n_hidden)
hpreact = bngain * bnraw + bnbias         # (B, n_hidden)

# Activation
h = torch.tanh(hpreact)                   # (B, n_hidden)

# Output
logits = h @ W2 + b2                      # (B, vocab_size)

# Loss (cross-entropy done manually)
logit_maxes = logits.max(1, keepdim=True).values
norm_logits = logits - logit_maxes
counts = norm_logits.exp()
counts_sum = counts.sum(1, keepdim=True)
counts_sum_inv = counts_sum**(-1)
probs = counts * counts_sum_inv
logprobs = probs.log()
loss = -logprobs[range(n), Yb].mean()
```

Now we backpropagate through EVERY SINGLE LINE, in reverse order.


## Backward Through Cross-Entropy Loss

Starting from loss and going backward:

```python
# dloss/dlogprobs
dlogprobs = torch.zeros_like(logprobs)
dlogprobs[range(n), Yb] = -1.0/n
```

Why -1.0/n? Because loss = -mean(selected logprobs). The derivative of -mean is -1/n for the selected elements, 0 for everything else.

```python
# dloss/dprobs (through log)
# logprobs = log(probs), so d(log(x))/dx = 1/x
dprobs = (1.0 / probs) * dlogprobs
```

```python
# dloss/dcounts_sum_inv and dloss/dcounts (through multiplication)
# probs = counts * counts_sum_inv
dcounts_sum_inv = (counts * dprobs).sum(1, keepdim=True)
dcounts = counts_sum_inv * dprobs
```

This is the product rule in action. For z = x * y: dz/dx = y, dz/dy = x.

```python
# dloss/dcounts_sum (through inverse)
# counts_sum_inv = counts_sum^(-1)
# d(x^(-1))/dx = -x^(-2)
dcounts_sum = (-counts_sum**(-2)) * dcounts_sum_inv
```

```python
# dloss/dcounts (through sum, accumulate)
# counts_sum = counts.sum(1, keepdim=True)
# sum broadcasts the gradient to all elements
dcounts += torch.ones_like(counts) * dcounts_sum
```

Important: += not =. The counts variable is used in TWO places (probs calculation and counts_sum), so gradients from both paths must be added.

```python
# dloss/dnorm_logits (through exp)
# counts = exp(norm_logits)
# d(exp(x))/dx = exp(x) = counts
dnorm_logits = counts * dcounts
```

```python
# dloss/dlogits (through subtraction of max)
# norm_logits = logits - logit_maxes
# logit_maxes is treated as constant (no gradient flows through max for training purposes)
dlogits = dnorm_logits.clone()
dlogits -= dnorm_logits.sum(1, keepdim=True)  # from the max subtraction path
```

Wait, why the subtraction? Because logit_maxes depends on logits. But Karpathy treats it as approximately constant. The full correct gradient of cross_entropy with respect to logits is:

```python
dlogits = probs.clone()
dlogits[range(n), Yb] -= 1
dlogits /= n
```

This is the well-known softmax gradient: predicted probabilities minus the one-hot target, divided by batch size. This is worth memorizing.


## Backward Through the Output Layer

```python
# logits = h @ W2 + b2
dh = dlogits @ W2.T          # (B, n_hidden)
dW2 = h.T @ dlogits          # (n_hidden, vocab_size)
db2 = dlogits.sum(0)         # (vocab_size,)
```

Matrix multiply backward rules:
- If C = A @ B, then dA = dC @ B.T and dB = A.T @ dC
- Bias gradient = sum over the batch dimension

This pattern repeats for every linear layer. Memorize it.


## Backward Through tanh

```python
# h = tanh(hpreact)
# d(tanh(x))/dx = 1 - tanh(x)^2
dhpreact = (1.0 - h**2) * dh
```

Simple and clean. The gradient of tanh at a point depends on the output value at that point.

If h is near 1 or -1 (saturated), then 1 - h^2 is near 0, and the gradient vanishes. This is the saturation problem from Video 4, now you can see it mathematically.


## Backward Through BatchNorm

This is the hardest part. BatchNorm has many intermediate variables and the gradients are tricky.

```python
# hpreact = bngain * bnraw + bnbias
dbngain = (bnraw * dhpreact).sum(0, keepdim=True)
dbnbias = dhpreact.sum(0, keepdim=True)
dbnraw = bngain * dhpreact
```

```python
# bnraw = bndiff * bnvar_inv
dbndiff = bnvar_inv * dbnraw
dbnvar_inv = (bndiff * dbnraw).sum(0, keepdim=True)
```

```python
# bnvar_inv = (bnvar + 1e-5)**(-0.5)
# d(x^(-0.5))/dx = -0.5 * x^(-1.5)
dbnvar = (-0.5 * (bnvar + 1e-5)**(-1.5)) * dbnvar_inv
```

```python
# bnvar = (1/(n-1)) * bndiff2.sum(0, keepdim=True)
dbndiff2 = (1.0/(n-1)) * torch.ones_like(bndiff2) * dbnvar
```

```python
# bndiff2 = bndiff**2
# d(x^2)/dx = 2x
dbndiff += 2 * bndiff * dbndiff2  # += because bndiff used in two places
```

```python
# bndiff = hprebn - bnmeani
dhprebn = dbndiff.clone()
dbnmeani = -dbndiff.sum(0, keepdim=True)
```

```python
# bnmeani = hprebn.mean(0, keepdim=True) = (1/n) * hprebn.sum(0, keepdim=True)
dhprebn += (1.0/n) * torch.ones_like(hprebn) * dbnmeani
```

The key difficulty: hprebn is used in TWO places (to compute the mean AND the difference from the mean). Both gradient paths must be accumulated.


## The BatchNorm Backward Shortcut

Instead of going through all those intermediate steps, there's a direct formula:

```python
dhprebn = (1.0/n) * bnvar_inv * (
    n * dbnraw 
    - dbnraw.sum(0) 
    - bnraw * (dbnraw * bnraw).sum(0)
)
```

This is mathematically equivalent but computed in one shot. It's faster and what PyTorch actually uses internally.


## Backward Through the Hidden Layer

```python
# hprebn = embcat @ W1 + b1
dembcat = dhprebn @ W1.T
dW1 = embcat.T @ dhprebn
db1 = dhprebn.sum(0)
```

Same matrix multiply pattern as the output layer.


## Backward Through Embedding

```python
# embcat = emb.view(B, -1)
demb = dembcat.view(emb.shape)

# emb = C[Xb] (embedding lookup)
dC = torch.zeros_like(C)
for k in range(Xb.shape[0]):
    for j in range(Xb.shape[1]):
        ix = Xb[k, j]
        dC[ix] += demb[k, j]
```

Or more efficiently:
```python
dC = torch.zeros_like(C)
dC.index_add_(0, Xb.view(-1), demb.view(-1, emb.shape[-1]))
```

The embedding lookup backward is a scatter-add: each example's gradient gets added to the corresponding row of the embedding table.


## Gradient Checking

How do you know your manual gradients are correct? Compare with PyTorch's autograd:

```python
# After manual backward
# Run autograd backward
loss.backward()

# Compare
print(torch.allclose(dW1, W1.grad))  # should be True
print((dW1 - W1.grad).abs().max())   # should be very small (< 1e-5)
```

cmp function Karpathy uses:
```python
def cmp(s, dt, t):
    ex = torch.all(dt == t.grad).item()
    app = torch.allclose(dt, t.grad)
    maxdiff = (dt - t.grad).abs().max().item()
    print(f'{s:15s} | exact: {ex} | approximate: {app} | maxdiff: {maxdiff}')
```


## Key Patterns to Remember

1. Addition: gradient passes through unchanged to both inputs
2. Multiplication (elementwise): gradient of one input = other input * output gradient
3. Matrix multiply: dA = dC @ B.T, dB = A.T @ dC
4. Sum (reducing a dimension): gradient broadcasts back (expand with ones)
5. Mean: gradient = 1/n broadcast back
6. Power: d(x^n)/dx = n * x^(n-1)
7. Exp: d(exp(x))/dx = exp(x)
8. Log: d(log(x))/dx = 1/x
9. tanh: d(tanh(x))/dx = 1 - tanh(x)^2
10. Variable used multiple times: ADD the gradients from each use

Rule 10 is the most common source of bugs. If a tensor is used in two different computations, you must += the gradients, not =.


## Shapes and Broadcasting in Backward Pass

When going backward through an operation that involved broadcasting, you need to sum over the broadcasted dimensions.

Example: if b has shape (100,) and was added to h of shape (32, 100), the forward broadcast expanded b. In backward, db = dh.sum(0) to collapse the batch dimension.

General rule: if a dimension was broadcast (expanded from 1 or added) in the forward pass, sum over that dimension in the backward pass.


## Key Takeaways from Video 5

1. Manual backprop builds irreplaceable intuition
2. The softmax/cross-entropy gradient is simply: (predictions - targets) / batch_size
3. Matrix multiply backward: dA = dC @ B.T, dB = A.T @ dC
4. When a variable is used multiple times, accumulate gradients with +=
5. Broadcasting in forward = summing in backward
6. BatchNorm backward is complex but has a clean shortcut formula
7. Always verify manual gradients against autograd
8. Embedding backward is a scatter-add operation

## Terms You Must Know Cold

- Manual backpropagation: computing gradients by hand without autograd
- Gradient checking: comparing manual gradients with autograd to verify correctness
- Scatter-add: adding values to specific indices of a tensor (embedding backward)
- Fused operations: combining multiple operations into one for efficiency
- Product rule: d(fg)/dx = f'g + fg'
- Multivariate chain rule: when a variable is used multiple times, sum the gradient contributions
- torch.allclose: checks if two tensors are approximately equal
- Broadcasting backward: sum over dimensions that were broadcast in forward pass
