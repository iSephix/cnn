"""A small trainable residual network shared across candidate output colors."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def logits(data, weights, hidden):
    """Combine the learned scorer with a residual that favors copying input cells."""
    width = data.shape[-1]
    result = data @ weights[:width] + 0.75 * data[:, 1]
    if hidden:
        kernels = weights[width:width + width*hidden].reshape(width, hidden)
        start = width + width*hidden
        embedded = np.tanh(data @ kernels + weights[start:start+hidden])
        result += embedded @ weights[start+hidden:]
    else:
        embedded = None
    return result, embedded


def loss(weights, data, labels, importance, hidden, penalty, allowed=None):
    n, palette, width = data.shape
    x = data.reshape(-1, width)
    parameters = weights.astype(np.float32)
    raw, embedding = logits(x, parameters, hidden)
    scores = raw.reshape(n, palette)
    if allowed is not None:
        scores = np.where(allowed, scores, -np.inf)
    log_probability = scores - logsumexp(scores, axis=1, keepdims=True)
    probability = np.exp(log_probability)
    gradient = probability
    gradient[np.arange(n), labels] -= 1
    gradient *= importance[:, None]
    error = gradient.ravel()
    parts = [x.T @ error]
    if hidden:
        output = parameters[-hidden:]
        hidden_error = error[:, None] * output * (1-embedding*embedding)
        parts.extend(((x.T @ hidden_error).ravel(), hidden_error.sum(axis=0), embedding.T @ error))
    total = -np.dot(importance, log_probability[np.arange(n), labels]) + penalty * np.dot(weights, weights) / 2
    return float(total), np.concatenate(parts).astype(np.float64) + penalty*weights


@dataclass
class Network:
    weights: np.ndarray
    hidden: int
    iterations: int

    def predict(self, frame, allowed=None):
        fields = frame.fields
        scores, _ = logits(fields.reshape(-1, fields.shape[-1]), self.weights, self.hidden)
        scores = scores.reshape(fields.shape[:2])
        if allowed is not None:
            scores = np.where(allowed, scores, -np.inf)
        return np.asarray(frame.colors)[scores.argmax(axis=1)].reshape(frame.grid.shape)


def select_pixels(frames, targets, limit, seed, masks=None):
    data = np.concatenate([frame.fields for frame in frames])
    own = np.concatenate([frame.grid.ravel() for frame in frames])
    expected = np.concatenate([target.ravel() for target in targets])
    colors = frames[0].colors
    label_map = np.full(10, -1, dtype=int)
    label_map[list(colors)] = np.arange(len(colors))
    labels = label_map[expected]
    allowed = np.concatenate(masks) if masks is not None else None
    selected = np.arange(len(labels)) if allowed is None else np.flatnonzero(allowed.sum(axis=1) > 1)
    if not len(selected):
        return None
    changed = own != expected
    if len(selected) > limit:
        random = np.random.default_rng(seed)
        priority = selected[changed[selected]]
        rest = selected[~changed[selected]]
        if len(priority) > limit//2:
            priority = random.choice(priority, limit//2, replace=False)
        if len(rest) > limit-len(priority):
            rest = random.choice(rest, limit-len(priority), replace=False)
        selected = np.sort(np.concatenate((priority, rest)))
    importance = np.where(changed[selected], 2.0, 1.0).astype(np.float32)
    importance /= importance.sum()
    return data[selected], labels[selected], importance, None if allowed is None else allowed[selected]


def initialize(width, hidden, seed):
    if not hidden:
        return np.zeros(width)
    rng = np.random.default_rng(seed)
    matrices = rng.normal(0, 1/np.sqrt(width), (width, hidden)).ravel()
    output = rng.normal(0, 0.1, hidden)
    return np.concatenate((np.zeros(width), matrices, np.zeros(hidden), output))


def fit(frames, targets, hidden=20, iterations=75, limit=720, seed=17, penalty=0.0015, initial=None, masks=None):
    """Fit on demonstrated pairs. Identical inputs with conflicting labels are allowed."""
    sample = select_pixels(frames, targets, limit, seed, masks)
    if sample is None:
        return None
    data, labels, importance, allowed = sample
    width = data.shape[-1]
    if initial is None:
        weights = initialize(width, hidden, seed)
    else:
        weights = np.asarray(initial, dtype=np.float64)
        if weights.shape != (width + hidden*(width+2),) or not np.isfinite(weights).all():
            raise ValueError('Invalid learned initialization for this neural readout')
    result = minimize(loss, weights, (data, labels, importance, hidden, penalty, allowed), jac=True,
                      method='L-BFGS-B', options={'maxiter': iterations, 'ftol': 1e-8, 'gtol': 1e-5})
    return Network(result.x.astype(np.float32), hidden, result.nit)
