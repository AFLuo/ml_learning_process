# What an MLP is

An **MLP** (multi-layer perceptron) is a stack of affine maps with a nonlinear
function between them:

$$\text{affine} \to \text{nonlinear} \to \text{affine} \to \cdots$$

"Perceptron" historically meant one neuron with a step function; "multi-layer" means
several layers of neurons, each connected to every unit of the previous one — hence
*fully connected*.

## Formulated, exactly as in the Day 3 code

For $X$ of shape $(N,2)$, a hidden layer of 16 units, and one output:

$$z_1 = X W_1 + \mathbf{1} b_1^{\top}, \qquad h = \operatorname{relu}(z_1), \qquad z_2 = h W_2 + \mathbf{1} b_2^{\top}$$

| quantity | shape | meaning |
|---|---|---|
| $X$ | $(N, 2)$ | $N$ points, 2 features |
| $W_1$ | $(2, 16)$ | 16 hidden units, each with a 2-D weight vector |
| $b_1$ | $(16,)$ | one bias per hidden unit |
| $z_1 = X W_1 + b_1$ | $(N, 16)$ | activation of each unit on each point |
| $h = \operatorname{relu}(z_1)$ | $(N, 16)$ | same, negatives clipped to zero |
| $W_2$ | $(16, 1)$ | combines the 16 units into one number |
| $z_2 = h W_2 + b_2$ | $(N, 1)$ | the **logit** — one number per point |

Compactly: $z = \operatorname{relu}(X W_1 + b_1)\, W_2 + b_2$.

The four arrays $W_1, b_1, W_2, b_2$ are the **parameters**:

$$2\cdot 16 + 16 + 16\cdot 1 + 1 = 65$$

Training changes only those 65 numbers; the architecture and the data are fixed.

## Why the relu is not optional

Without it, the two affine maps collapse into one:

$$(X W_1 + b_1) W_2 + b_2 = X (W_1 W_2) + (b_1 W_2 + b_2) = X \tilde W + \tilde b$$

which is a single layer — a straight-line decision boundary, however many units you
stack. The relu is applied **elementwise**, so it bends each unit's output at zero,
and the next layer combines those bends into a curved boundary. For two moons, that
curvature is exactly what is needed.

Read the **columns** of $W_1$ as 16 detectors: column $j$ is a 2-D direction, and
unit $j$ answers "how far along direction $j$ is this point", clipped at zero. The
second layer then weighs those 16 answers.

## Prediction and loss

The logit $z_2$ is not a probability; the sign is the prediction:

$$\hat{y} = \operatorname{sign}(z_2)$$

For targets $y \in \{-1,+1\}$, the loss the Day 3 loop minimises is

$$L = \frac{1}{N}\sum_{n=1}^{N} \log\left(1 + e^{-y_n z_n}\right)$$

Small when $y_n z_n$ is large and positive (correct and confident); growing linearly
when confidently wrong. It needs only `exp`, `log`, `sum` and a division — everything
the `Tensor` engine already has.

## What training does

Repeat: compute $L$ from the current four arrays, get the gradient of $L$ with respect
to each, and move each array a little opposite its gradient.

An MLP is nothing more than that expression plus a loop that nudges 65 numbers until
the expression classifies the points.

## What changes later

The surrounding structure — parameters, forward pass, scalar loss, backward, step —
stays the same. What changes is the middle: convolution instead of $X W_1$ on Day 4,
attention instead of $\operatorname{relu}(\cdot) W_2$ in Week 2. The loop does not
change at all.
