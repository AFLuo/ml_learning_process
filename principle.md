# Principles

Two decisions come up every time you build a network: **what shape it has** and
**what scalar it minimizes**. This note is the reference for both.

---

# Part 1 — Architecture

## 1. The output layer is linear

Two reasons, one semantic and one numerical.

**Semantic.** A relu output is $\ge 0$, but a logit must express "for" and "against",
so its range must be all of $\mathbb{R}$. For targets $y\in\{-1,+1\}$, clipping at
zero makes half the labels unreachable.

**Numerical.** The nonlinearity for classification already lives in the loss:

$$L=\log\left(1+e^{-yz}\right)$$

which is sigmoid + cross-entropy written so that it never evaluates $e^{z}$ for large
$z$ and never takes $\log 0$. Putting a sigmoid in the layer and a `BCELoss` on top
applies it twice: the loss saturates, gradients vanish, and $\log 0$ appears.

If the output went through relu, every example with a negative logit would have
gradient exactly $0$ — roughly half the data would stop teaching the model.

**Rule:** the last layer is linear and produces whatever the loss expects.

| output must be | last layer | because |
|---|---|---|
| unbounded score | identity | regression, logits |
| probability in $(0,1)$ | sigmoid, or folded into the loss | BCELoss expects probabilities |
| action in $[-1,1]$ | tanh | bounded control output |
| non-negative (rate, variance) | softplus or exp | positivity is semantic |

## 2. A nonlinearity between every pair of linear maps

Two linear maps in a row collapse into one:

$$(XW_1+b_1)W_2+b_2=X(W_1W_2)+(b_1W_2+b_2)=X\tilde W+\tilde b$$

So the shape is $\text{linear} \to \text{nonlinear} \to \cdots \to \text{linear}$, and the last one is bare.
Every other relu sits after an affine transform and before the next one.

## 3. Linear = mix, nonlinear = bend

- **Linear** layers re-weight and combine features. Each output is a weighted sum of
  inputs. They cannot produce anything but an affine function.
- **Nonlinear** layers bend. They are what lets the composition represent curved
  boundaries and interactions.

A network alternates because it needs both jobs: mix the input into many directions,
bend each, mix the results into the output.

**Diagnostic:** if removing the activations doesn't change accuracy, the task was
affine and the depth was pointless.

## 4. Sizing

There is no formula, but there are anchors.

| setting | typical width | reason |
|---|---|---|
| 2-D toy | 8–32 | boundary is simple; 4 underfits, 512 gains nothing on 200 points |
| MLP on MNIST | 128–512 | 10 classes, 784 inputs |
| CNN stages | $32 \to 64 \to 128 \to 256$ channels | double channels as spatial size halves, keeping FLOPs per stage roughly constant |
| Transformer | $d_{\text{model}}$ 512–4096, FFN $4\times$ | the 4× expansion is empirical and stuck |

Two rules:

- **Capacity tracks data.** 65 parameters for 200 points is comfortable; 100k for 200
  points memorizes.
- **Let the loss curves decide.** Train loss plateaus high → wider or deeper. Train
  low and validation high → smaller, or regularize. One experiment gives the answer.

## 5. Why real architectures are shaped the way they are

Four drivers, in the order they usually decide things.

**1. The output/loss contract.** Fixes the last layer and the loss. Not negotiable.

**2. The input's structure.** This is where architecture actually comes from.

| block | prior it encodes |
|---|---|
| convolution | locality and translation symmetry: share weights across positions |
| attention | content-based routing, permutation-equivariant over tokens |
| FFN in a transformer | per-token mixing; explicitly *not* across tokens |
| residual add | identity path so gradients survive depth |
| layer norm | stable activation scale across depth |
| MLP | no structural prior: treats input as an unordered bag of features |

**3. Trainability.** Depth is usable only with residuals, normalization and careful
init. A 50-layer net without skip connections does not train, at any width.

**4. Empiricism.** Most remaining choices are "this won a benchmark and everyone
copied it", refined by ablation. Theory mostly rules things out.

## 6. Decision procedure

1. **What is the output?** → last layer + loss.
2. **What structure does the input have?** → block type.
3. **How much data?** → width and depth.
4. **Does it train at all?** → residual, norm, init, lr.
5. **Measure, then change one thing at a time.**

---

# Part 2 — Why the loss has this form

## 7. What a loss must do

1. minimum when the model is right;
2. differentiable, with a usable gradient;
3. bounded, informative gradients even when confidently wrong;
4. a consistent scale across batch sizes.

The 0–1 loss (mistake count) fails (2): it is a step function with gradient zero
almost everywhere. That is why nobody trains on accuracy directly.

## 8. Derivation: Bernoulli model, maximum likelihood

Model the positive class with the logistic function:

$$P(y=+1\mid x)=\sigma(z)=\frac{1}{1+e^{-z}}$$

Maximum likelihood picks parameters making the observed labels most probable; for one
example, negative log-likelihood is $L=-\log P(y\mid x)$. Take both cases:

$$y=+1:\quad -\log\sigma(z)=\log\left(1+e^{-z}\right)$$

$$y=-1:\quad -\log\left(1-\sigma(z)\right)=\log\left(1+e^{z}\right)$$

Both are the same expression in $yz$:

$$L=\log\left(1+e^{-yz}\right)$$

So the form is not invented — it is the negative log-likelihood of a Bernoulli model
whose log-odds are linear in $x$.

## 9. The gradient it produces

$$\frac{dL}{dz}=\sigma(z)-\mathbb{1}[y=+1]$$

predicted probability minus target probability, always in $(-1,1)$:

| state | $\sigma(z)$ | gradient | behaviour |
|---|---|---|---|
| confidently correct | $\approx 1$ | $\approx 0$ | stops pushing |
| unsure | $0.5$ | $\pm 0.5$ | learns fastest |
| confidently wrong | $\approx 0$ | $\approx \pm 1$ | keeps pushing hard |

## 10. Why not the alternatives

| loss | $\partial L/\partial z$ | problem |
|---|---|---|
| 0–1 | $0$ a.e. | no gradient |
| squared error on $\sigma(z)$ | $2(\sigma-y)\,\sigma(1-\sigma)$ | vanishes when confidently wrong |
| squared error on $z$ | $2(z-y)$ | unbounded; not a proper scoring rule |
| log loss on $z$ | $\sigma(z)-t$ | bounded, never vanishes when wrong |

The third row is why "cross-entropy, not MSE" for classification.

## 11. Why $1/N$

Averaging makes the loss independent of batch size, so the gradient magnitude — and
the learning rate that works — is the same for 32 examples or 200. Summing would scale
gradients with $N$.

## 12. Numerical stability

$\log\left(1+e^{u}\right)$ overflows when $u$ is large. The stable evaluation is
$\operatorname{softplus}(u)=\max(u,0)+\log\left(1+e^{-\lvert u\rvert}\right)$, which is
what `binary_cross_entropy_with_logits` does internally — hence "with logits" versions
everywhere.

## 13. The same recipe generalizes

| task | model | loss |
|---|---|---|
| binary | $\sigma(z)$ | $\log\left(1+e^{-yz}\right)$ |
| multi-class | $\operatorname{softmax}(z)$ | $-z_c+\log\sum_j e^{z_j}$ |
| regression, Gaussian noise | $z$ | $\tfrac12(z-y)^2$ |
| counts, Poisson | $e^{z}$ | $e^{z}-yz$ |

Pick a distribution, take negative log-likelihood, and the loss falls out. Which is
also why the output layer is linear: the network predicts the distribution's natural
parameter, and the loss converts it into a number to minimize.
