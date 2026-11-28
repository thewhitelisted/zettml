# An overview of gradient descent optimization algorithms
## stochastic gradient descent 
for sgd, perform a parameter update for each training example $x^{(i)}$ and label $y^{(i)}$:
$$
\theta=\theta - \eta* \nabla_{\theta}J(\theta;x^{(i)};y^{(i)})
$$

sgd performs one update at a time instead of in batches. it's much faster than batch gd. sgd performs frequent updates with high variance that causes the objective function to fluctuate heavily.

sgd's fluctuations enable it to jump to new and potentially better local minima. this ultimately complicates convergence to the exact minimum, as sgd will keep overshooting. however it has been shown that decreasing the learning rate slowly results in the same convergence behaviour as batch gd, almost certainly converging to a local/global min for non-convex/convex optimization respectively

```python
for i in range(nb_epochs): 
	np.random.shuffle(data) 
	for example in data: 
		params_grad = evaluate_gradient(loss_function, example, params) 
		params = params - learning_rate * **params_grad**
```
## momentum
sgd has trouble navigating ravines (areas where the surface curves much more steeply in one dimension than in another, which are common around local optima)