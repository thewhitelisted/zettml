# Backpropagation

**Intuition:** 
Backpropagation is a machine learning concept that breaks down expressions into computational graphs that make computing derivatives far easier.  

**Mechanics / Math:**
1. take your expression and separate it into intermediary variables so that every function's output has a variable
2. turn those functions into a computational graph where inputs point to outputs until you reach the target expression
3. starting from the output node, move towards the beginning of the graph, factoring and merging all paths which originated at that point (factoring paths)

```python
w = [2,-3,-3] # assume some random weights and data
x = [-1, -2]

# forward pass
dot = w[0]*x[0] + w[1]*x[1] + w[2]
f = 1.0 / (1 + math.exp(-dot)) # sigmoid function

# backward pass through the neuron (backpropagation)
ddot = (1 - f) * f # gradient on dot variable, using the sigmoid gradient derivation
dx = [w[0] * ddot, w[1] * ddot] # backprop into x
dw = [x[0] * ddot, x[1] * ddot, 1.0 * ddot] # backprop into w
# we're done! we have the gradients on the inputs to the circuit
```

**Trade-offs & Failure Modes:**
if you instead wanted to get the derivative of all outputs with respect to one input, then forward-mode differentiation is a far better use. forward-mode is also faster if your graph has a function with a lot of outputs

---
**Links:**
- **Depends on:** [[]]
- **Enables / Leads to:** [[]]
- **Contrast with:** [[]]
- **Sources:** [Colah: Calculus on Computational Graphs](https://colah.github.io/posts/2015-08-Backprop/) [read]; [CS231n: Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/) [read]