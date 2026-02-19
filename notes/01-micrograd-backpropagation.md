# Video 1: Micrograd and Backpropagation

Source: https://youtu.be/VMj-3S1tku0

This is the foundation of everything. If you understand this video deeply, the rest of the series becomes 10x easier.


## What is a Neural Network?

A neural network is just a mathematical function. It takes numbers in, does math, and gives numbers out. That's it.

Think of it like a recipe (vantakaalu chesే recipe). You put in ingredients (inputs), follow steps (math operations), and get a dish (output). The "learning" part is adjusting the recipe based on whether the dish tasted good or bad.

Real example: You type "Hyderabad best biryani" into Google. A neural network takes your words (converted to numbers), does millions of math operations, and outputs a ranked list of restaurants. It learned which restaurants to rank higher by looking at millions of previous searches.


## What is a Derivative?

A derivative tells you: if I change this input a tiny bit, how much does the output change?

Telugu way to think about it: Nuvvu AC temperature 1 degree thaggisthe, room entha cool avuthundi? That rate of change IS the derivative.

If you change AC from 24 to 23 and the room gets 2 degrees cooler, the derivative is -2 (negative because temperature went down when you decreased the setting).

Mathematically: derivative of f(x) at point x = limit as h approaches 0 of [f(x+h) - f(x)] / h

In code:
```python
def derivative(f, x, h=0.0001):
    return (f(x + h) - f(x)) / h
```

Why does this matter? Because derivatives tell us which direction to adjust our neural network's numbers to make it better. This is the entire basis of learning.


## What is a Gradient?

A gradient is just a collection of derivatives. When you have multiple inputs, the gradient tells you the derivative with respect to each input.

Example: You're making chai. The taste depends on sugar amount, tea powder amount, and milk amount. The gradient tells you:
- If I add a little more sugar, taste changes by +0.3 (gets better)
- If I add more tea powder, taste changes by +0.1 (slightly better)  
- If I add more milk, taste changes by -0.2 (gets worse)

So the gradient is [+0.3, +0.1, -0.2]. This tells you: add more sugar, add a bit more tea powder, reduce milk.

In neural networks, we have thousands or millions of these "ingredients" (called parameters/weights), and the gradient tells us how to adjust ALL of them at once.


## The Chain Rule

This is the most important math concept in all of deep learning.

Chain rule says: if y depends on u, and u depends on x, then the rate of change of y with respect to x = (rate of change of y with respect to u) * (rate of change of u with respect to x)

dy/dx = dy/du * du/dx

Telugu analogy: 
- Nuvvu phone brightness peenchithey (x changes), battery faster drain avuthundi (u changes)
- Battery fast drain aithey, phone hot avuthundi (y changes)
- So brightness to heat connection = (battery drain rate from brightness) * (heat rate from battery drain)

In code this is simple multiplication. And this is exactly what backpropagation does, it applies the chain rule backwards through the entire network.


## What is Backpropagation?

Backpropagation = backward propagation of errors. It's just the chain rule applied systematically from the output back to the input.

Step by step:
1. Forward pass: push input through the network, get output
2. Calculate loss: how wrong is the output compared to what we wanted?
3. Backward pass: use chain rule to calculate gradient of loss with respect to every single parameter
4. Update: nudge each parameter in the direction that reduces the loss

Think of it like this: You cooked biryani and it's too salty (that's the loss/error). You trace back:
- Final step was adding salt (reduce salt next time, gradient is negative)
- Before that you added masala which also has salt (reduce masala a bit too)
- The rice was pre-soaked in salted water (reduce that salt too)

You're propagating the error "too salty" backwards through every step of the recipe. That's backpropagation.


## What is a Computational Graph?

A computational graph is a visual way to represent math operations as a graph of nodes and edges.

Example: L = (a * b + c) * d

This becomes:
```
a --\
     *--> e --\
b --/          +--> f --\
               |         *--> L
c -------------/        /
                       /
d --------------------/
```

Where e = a*b, f = e+c, L = f*d

Why do we care? Because backpropagation walks backwards through this graph. At each node, it applies the chain rule. The graph makes it systematic and automatic.


## The Value Class (Micrograd Core)

Karpathy builds a Value class that:
- Stores a number (the data)
- Tracks what operation created it (add, multiply, etc.)
- Tracks its children (what values were used to create it)
- Stores its gradient
- Has a backward function that computes local gradients

```python
class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
    
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out
    
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out
```

Key insight: For addition, the local gradient is 1 (both inputs). For multiplication, the local gradient of one input is the other input's value.

Why += for gradients? Because a value might be used multiple times in the graph. Each use contributes to the total gradient. This is called the multivariate chain rule.


## Local Gradients for Each Operation

Addition: d(a+b)/da = 1, d(a+b)/db = 1
The gradient just flows through unchanged. Both inputs get the same gradient as the output.

Multiplication: d(a*b)/da = b, d(a*b)/db = a
Each input's gradient is the OTHER input's value times the output gradient.

Power: d(a^n)/da = n * a^(n-1)

Tanh: d(tanh(x))/dx = 1 - tanh(x)^2
If t = tanh(x), then gradient = 1 - t^2

ReLU: d(relu(x))/dx = 1 if x > 0, else 0
Either the gradient passes through fully, or it's completely blocked.

Exp: d(e^x)/dx = e^x
The gradient of exp is just exp itself.


## Topological Sort

Before doing backpropagation, we need to process nodes in the right order. We need to process a node only after all the nodes that depend on it have been processed.

This ordering is called topological sort. It's like saying: before you can calculate how salt affects the final taste, you first need to know how the final taste depends on the curry, and how the curry depends on the salt.

```python
def backward(self):
    topo = []
    visited = set()
    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build_topo(child)
            topo.append(v)
    build_topo(self)
    
    self.grad = 1.0
    for v in reversed(topo):
        v._backward()
```

The output node starts with gradient 1.0 (the derivative of something with respect to itself is 1).


## What is a Neuron?

A single neuron does: output = activation(w1*x1 + w2*x2 + ... + wn*xn + b)

Where:
- x1, x2, ..., xn are inputs
- w1, w2, ..., wn are weights (learnable parameters)
- b is bias (also learnable)
- activation is a non-linear function like tanh or ReLU

Telugu analogy: A neuron is like a judge in a cooking competition. It looks at different aspects of the dish (inputs), gives each aspect a personal importance score (weights), adds a personal bias, and then gives a final score (output).

Different judges (neurons) care about different things. One might care more about taste (high weight for taste), another about presentation (high weight for looks).


## What is a Layer?

A layer is just multiple neurons that all take the same inputs but have different weights.

Like having 10 judges all tasting the same biryani. Each gives their own score based on their own preferences. Together they capture different aspects of the input.

```python
class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]
    
    def __call__(self, x):
        return [n(x) for n in self.neurons]
```


## What is an MLP (Multi-Layer Perceptron)?

Stack multiple layers together. Output of one layer becomes input to the next.

Layer 1 captures simple patterns.
Layer 2 combines simple patterns into medium patterns.
Layer 3 combines medium patterns into complex patterns.

Like a company hierarchy:
- Interns (layer 1) gather raw data
- Team leads (layer 2) summarize the data into insights
- Manager (layer 3) makes the final decision based on insights

```python
class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]
    
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```


## What is a Loss Function?

The loss function measures how wrong our predictions are. Lower loss = better predictions.

Common loss functions:
- Mean Squared Error (MSE): average of (predicted - actual)^2
- Cross Entropy: used for classification tasks

Telugu analogy: You're throwing darts at a target. The loss is the average distance of your darts from the bullseye. Training the network is like practicing to reduce that average distance.

```python
# Simple MSE loss
loss = sum((predicted - actual)**2 for predicted, actual in zip(predictions, targets))
```


## Gradient Descent

Once we have gradients, we update parameters:

new_weight = old_weight - learning_rate * gradient

The learning rate controls how big each step is. Too big and you overshoot. Too small and training takes forever.

Telugu analogy: You're walking down a hill blindfolded (gradient descent). The gradient tells you which direction is downhill. The learning rate is your step size. Big steps get you down faster but you might step over a cliff. Small steps are safe but slow.

```python
for p in model.parameters():
    p.data -= learning_rate * p.grad
```

IMPORTANT: You must zero out gradients before each backward pass, otherwise they accumulate.

```python
for p in model.parameters():
    p.grad = 0.0
```


## Training Loop

The complete training process:

```python
for step in range(num_steps):
    # Forward pass
    predictions = [model(x) for x in inputs]
    loss = compute_loss(predictions, targets)
    
    # Zero gradients
    for p in model.parameters():
        p.grad = 0.0
    
    # Backward pass
    loss.backward()
    
    # Update parameters
    for p in model.parameters():
        p.data -= learning_rate * p.grad
    
    print(f"Step {step}, Loss: {loss.data}")
```

This loop runs hundreds or thousands of times. Each iteration makes the model slightly better.


## Key Takeaways from Video 1

1. Neural networks are just math functions with tunable parameters
2. Derivatives tell us how to adjust parameters to reduce error
3. Chain rule lets us compute derivatives through complex compositions
4. Backpropagation is just the chain rule applied systematically backward through a computational graph
5. A neuron = weighted sum + bias + activation function
6. Training = forward pass, compute loss, backward pass, update weights, repeat
7. The gradient always points in the direction of steepest increase, so we go in the OPPOSITE direction (gradient descent)

## Terms You Must Know Cold

- Forward pass: computing the output from inputs
- Backward pass: computing gradients from output back to inputs
- Loss: how wrong the model is
- Gradient: direction and magnitude of steepest increase for each parameter
- Learning rate: step size for parameter updates
- Epoch: one complete pass through all training data
- Parameter: a learnable number in the network (weights and biases)
- Activation function: non-linear function applied after weighted sum (tanh, ReLU, sigmoid)
- Computational graph: DAG representation of math operations
- Topological sort: ordering nodes so dependencies come first
