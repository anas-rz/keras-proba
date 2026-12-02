# Keras Probability

**Know when your Keras model is guessing.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Keras 3](https://img.shields.io/badge/keras-3.0+-red.svg)](https://keras.io/)
[![Multi-Backend](https://img.shields.io/badge/backends-PyTorch%20%7C%20JAX%20%7C%20TensorFlow-brightgreen)](https://keras.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A standard neural network answers every input with the same confidence, including inputs it has
never seen anything like. `keras_proba` lets your Keras 3 models say **"I'm not sure"**. You get
calibrated probabilities, error bars, and prediction sets with a provable coverage guarantee, on
**TensorFlow**, **JAX** and **PyTorch**, without leaving `model.fit`.

```python
conformal = keras_proba.postprocessing.SplitConformalRegressor(alpha=0.1)
conformal.fit(y_cal, model.predict(x_cal))
lower, upper = conformal.predict_interval(model.predict(x_test))  # Contains the truth ≥ 90% of the time.
```

These three lines go after any trained regressor. You don't retrain, change the architecture or
switch frameworks.

---

## Why keras-proba

| You want | keras-proba gives you |
|---|---|
| **A model that flags what it doesn't know** | Out-of-distribution inputs get near-uniform predictions instead of confident wrong answers ([SNGP](guides/sngp.md), [Bayesian layers](guides/bayesian.md)). |
| **Confidence that matches reality** | When the model says 80%, it is right about 80% of the time ([calibration](guides/calibration.md)). |
| **Results fast** | Post-processing works on models you have **already trained**. Fitting it takes seconds on a held-out set. |
| **Almost no extra work** | Drop-in Keras layers, losses, metrics and callbacks. You keep using `compile`, `fit` and `save`, on any backend. |
| **Confidence it's correct** | Ported from Google's [TensorFlow Model Garden](https://github.com/tensorflow/models) and [TensorFlow Probability](https://github.com/tensorflow/probability), and checked for [numerical parity](testing.md) against them on all three backends. |

!!! success "The guarantee"
    Most ML promises are empirical. [Conformal prediction](guides/conformal.md) comes with a
    guarantee you can prove: if your calibration and test data come from the same distribution,
    the intervals or sets contain the true label with probability at least $1 - \alpha$,
    **for any model**. keras-proba uses the exact order statistic, so coverage is neither under-
    nor over-stated, and the test suite checks it on real fits.

---

## Start small and go further

Start with step 1. It takes minutes and leaves your model untouched. Go further when you need to.

| Step | Time | What you add | Use |
|---|---|---|---|
| **1. Measure** | Minutes | See how over- or under-confident your model is | [`ExpectedCalibrationError`](api/metrics.md#keras_proba.metrics.ExpectedCalibrationError), [`BrierScore`](api/metrics.md#keras_proba.metrics.BrierScore) |
| **2. Fix, post hoc** | Minutes, no retraining | Calibrated probabilities; intervals or sets with guaranteed coverage | [`TemperatureScaling`](api/postprocessing.md#keras_proba.postprocessing.TemperatureScaling), [`SplitConformalRegressor`](api/postprocessing.md#keras_proba.postprocessing.SplitConformalRegressor), [`SplitConformalClassifier`](api/postprocessing.md#keras_proba.postprocessing.SplitConformalClassifier) |
| **3. Predict a distribution** | Swap the output layer | A noise level per input; multi-modal targets | [`GaussianHead`](api/layers.md#keras_proba.layers.GaussianHead) + [`GaussianNLL`](api/losses.md#keras_proba.losses.GaussianNLL), [`MixtureGaussianHead`](api/layers.md#keras_proba.layers.MixtureGaussianHead) + [`MixtureGaussianNLL`](api/losses.md#keras_proba.losses.MixtureGaussianNLL) |
| **4. Uncertainty-aware model** | Swap or wrap a few layers | Uncertainty that grows away from the training data | SNGP: [`SpectralNormalization`](api/layers.md#keras_proba.layers.SpectralNormalization) + [`RandomFeatureGaussianProcess`](api/layers.md#keras_proba.layers.RandomFeatureGaussianProcess), or [`GaussianProcessClassificationHead`](api/layers.md#keras_proba.layers.GaussianProcessClassificationHead); Bayesian: `DenseFlipout`, `Conv{1,2,3}DFlipout`, ... |

---

## Installation

```bash
pip install "keras-proba[jax]"   # Or [torch], [tensorflow].
```

Keras 3 needs one backend. The extra installs it, or use plain `pip install keras-proba` if you
already have one.

---

## A first example: a classifier that knows when it's out of its depth

```python
import numpy as np
import keras
import keras_proba

x = np.random.normal(size=(512, 2)).astype("float32")
y = (x[:, 0] * x[:, 1] > 0).astype("int32")

inputs = keras.Input((2,))
hidden = keras.layers.Dense(64, trainable=False)(inputs)  # A frozen random projection.
hidden = keras_proba.layers.SpectralNormalization(keras.layers.Dense(64, activation="relu"))(hidden)
logits = keras_proba.layers.GaussianProcessClassificationHead(
    inner_dim=0,
    num_classes=2,
    temperature=np.pi / 8,
    normalize_input=False,
    scale_random_features=True,
    custom_random_features_initializer=keras.initializers.RandomNormal(stddev=1.0),
)(hidden)
model = keras.Model(inputs, logits)

model.compile(
    optimizer="adam",
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy", keras_proba.metrics.ExpectedCalibrationError(from_logits=True)],
)
model.fit(x, y, epochs=10, verbose=0, callbacks=[keras_proba.callbacks.ResetCovarianceCallback()])

probs = keras.ops.softmax(model.predict(np.array([[0.5, 0.5], [8.0, -8.0]], "float32"), verbose=0))
# Confident near the data, close to uniform far from it.
```

**Next:** go through [Getting Started](getting_started.md) (about 10 minutes), read the
[guide](guides/sngp.md) for your problem, or open an [example notebook](examples/index.md) in
Google Colab.

---

## Built on research, tested against the references

Every method comes from peer-reviewed work, cited in its guide: SNGP (Liu et al., NeurIPS 2020),
Flipout (Wen et al., ICLR 2018), temperature scaling (Guo et al., ICML 2017), adaptive prediction
sets (Romano et al., NeurIPS 2020) and others. More than 200 tests run on **each** backend:

- **Parity** with the original implementation (Model Garden, TensorFlow Probability, PyTorch, SciPy), with both fed the same weights and random draws.
- **Training**: on real fits, each method does what it promises: uncertainty out of distribution, better calibration, and the theoretical conformal coverage.
- **Serialization**: `model.save` / `keras.models.load_model` round trips.

The parity tests also found problems in the references themselves. For example, TFP's Brier
decomposition can be off by up to 0.39, and its local reparameterization gives NaN gradients on
all-zero inputs. keras-proba fixes each of these and has a test for each fix: see
[Testing](testing.md#differences-from-the-references).

---

## Your existing workflow keeps working

- **Your choice of backend**: the same code runs on TensorFlow, JAX and PyTorch.
- **Your models save as usual**: every layer, loss and metric is registered with Keras for `model.save`.
- **Your trained models stay as they are**: post-processing wraps them and never modifies them.
- **MIT license**: free to use in commercial and research work.

If keras-proba helped you, please [star it on GitHub](https://github.com/anas-rz/keras-proba).
Stars help other Keras users find it. [Issues and pull requests](https://github.com/anas-rz/keras-proba/issues)
are welcome.
