# calculus on computational graphs: backpropagation
back prop is the key algo that makes training deep models computationally tractable. for modern NN's, it makes gradient descent really fast (as much as ten million times as fast).

also useful for many other areas such as weather forecasting or analyzing numerical stability. general name is "reverse-mode differentiation"

also good for calculating derivatives quickly.
## computational graphs
we can think of mathematical expressions as computational graphs. eg. consider $e = (a+b) * (b + 1)$. we have three operations: two additions and one multiplication. let's introduce two intermediary variables, c and d so that every function's output has a variable:

$$
c=a+b\\
d=b+1\\
e=c*d
$$

if we turn each of the operations along with the input variables as nodes, then we can create a computational graph. 
![[computational_graph_example.png]]

we can eval the expression by setting the input variables to certain values and computing nodes up through the graph. eg. $a=2$ and $b=1$

![[comp_graph_inputs.png]]

which evaluates to 6 in this case.
## derivatives on computational graphs
the key is understanding derivatives on the edges. if a directly affects c, then we want to know how it affects c. if a changes a little bit, then how does c change? this is just the partial of c with respect to a:
$$
\frac{\partial}{\partial a}(a+b)=\frac {\partial a}{\partial a}+\frac {\partial b}{\partial a}=1\\
\frac {\partial}{\partial u}uv=u\frac {\partial v}{\partial u}+v\frac {\partial u}{\partial u}=v
$$

here is the graph with derivative on each edge labeled:
![[comp_graph_derivative.png]]

what if instead, we wanted to look at the connection between nodes that aren't directly connected? general rule is to sum over all possible paths from one node to the other, multiplying the derivatives on each edge of the path together. in our original example, to get the derivative of e with respect to b we get:
$$
\frac{\partial e}{\partial b}=1*2+1*3
$$
## factoring paths
the issue with summing over the paths is that it's very easy to get a combinatorial problem in the number of possible paths. if we have some graph XYZ where x connects to y connects to z and the edges have three parameters each, then we would need to account for 9 different paths. it's very easy for the number of paths to grow exponentially as it becomes more complicated.
![[comp_graph_factor.png]]

instead of just summing over the paths, we factor instead:
$$
\frac{\partial Z}{\partial X}=(\alpha+\beta+\gamma)(\delta+\epsilon+\zeta)
$$

this is where forward and reverse-mode differentiation come in. they're (efficient) algorithms for computing the sum by factoring the paths. they compute the same sum more effectively by merging paths back at each node

forward-mode starts at an input to the graph and moves towards the end. at each node, it sums all paths feeding in. each of those paths represent one way the input affects the node. adding them up gives us the total way in which the node is affected by the inputs.
![[forward-mode_differentiation.png]]

reverse-mode starts at an output of the graph and moves towards the beginning. at each node merge all paths which originated at that point.
![[reverse-mode_differentiation.png]]
## computational victories
so why would anyone care about reverse-mode? well reverse-mode, unlike forward-mode, gives us the derivative with respect to EVERY node. it's very big for computation because an operation that would take you a substantial amount of time gets trivialized by reverse-mode

for training, think of the cost as a function of its parameters. calculating the derivatives of the cost with respect to params for use in gradient descent. 

code eg.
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