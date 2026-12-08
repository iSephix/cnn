"""Train a genuine recurrent proposer on executed positive and negative program traces."""
from base64 import b64decode, b64encode
from dataclasses import dataclass
from zlib import compress, decompress

import numpy as np
from scipy.special import logsumexp

from .evidence import observe
from .programs import INDEX, OPERATIONS, can_apply, edit, make_task


@dataclass
class Policy:
    weights: dict
    root_only: bool

    def step(self, profile, hidden=None):
        w = self.weights
        value = profile @ w['in'] + w['bias']
        if hidden is not None:
            value = value + hidden @ w['state']
        state = np.tanh(value)
        logits = state @ w['out'] + w['output']
        return state, np.exp(logits - logsumexp(logits))

    def encode(self):
        packed = {key: {'shape': value.shape,
                        'data': b64encode(compress(value.astype('<f4').tobytes())).decode('ascii')}
                  for key, value in self.weights.items()}
        return {'root_only': self.root_only, 'packed_f32': packed}

    @classmethod
    def read(cls, record):
        if 'packed_f32' in record:
            weights = {key: np.frombuffer(decompress(b64decode(value['data'])), dtype='<f4').reshape(value['shape'])
                       for key, value in record['packed_f32'].items()}
        else:
            weights = {key: np.asarray(value, dtype=np.float32) for key, value in record['weights'].items()}
        return cls(weights, record['root_only'])


def inputs(evidence, last, depth):
    action = np.zeros(len(OPERATIONS)+1, dtype=np.float32)
    action[-1 if last is None else INDEX[last]] = 1
    return np.concatenate((evidence.features, action, [depth/6])).astype(np.float32)


def trace(task, path, random, root_only=False):
    scenes, targets = make_task(task)
    root = observe(scenes, targets)
    features, labels, invalid = [], [], []
    last = None
    for level, operation in enumerate(path):
        actual = observe(scenes, targets)
        features.append(inputs(root if root_only else actual, last, level))
        labels.append(INDEX[operation])
        negatives = np.zeros(len(OPERATIONS), dtype=bool)
        for rival in random.sample(OPERATIONS, min(12, len(OPERATIONS))):
            if rival == operation:
                continue
            if not can_apply(rival, scenes):
                negatives[INDEX[rival]] = True
                continue
            potential = [edit(scene, rival) for scene in scenes[:len(targets)]]
            if any(scene is None for scene in potential):
                negatives[INDEX[rival]] = True
            elif level+1 == len(path):
                check = observe(potential, targets)
                negatives[INDEX[rival]] = not check.exact_shapes or check.pixel_error > 0
        invalid.append(negatives)
        next_scenes = tuple(edit(scene, operation) for scene in scenes)
        if any(scene is None for scene in next_scenes):
            raise ValueError(f'Faulty training trace at {operation}')
        scenes = next_scenes
        last = operation
    final = observe(scenes, targets)
    if not final.exact_shapes or final.pixel_error > 0:
        raise ValueError('Training traces must reproduce all demonstrations')
    return np.asarray(features), np.asarray(labels), np.asarray(invalid)


def batch(values):
    width = values[0][0].shape[1]
    length = max(len(y) for _, y, _ in values)
    x = np.zeros((length, len(values), width), dtype=np.float32)
    y = np.zeros((length, len(values)), dtype=int)
    active = np.zeros(y.shape, dtype=np.float32)
    negatives = np.zeros((*y.shape, len(OPERATIONS)), dtype=np.float32)
    for index, (features, labels, invalid) in enumerate(values):
        n = len(labels)
        x[:n, index] = features
        y[:n, index] = labels
        active[:n, index] = 1
        negatives[:n, index] = invalid
    return x, y, active, negatives


def gradients(weights, x, y, active, negatives):
    n, size, _ = x.shape
    hidden = np.zeros((n+1, size, weights['state'].shape[0]), dtype=np.float32)
    for step in range(n):
        hidden[step+1] = np.tanh(x[step] @ weights['in'] + hidden[step] @ weights['state'] + weights['bias'])
    scores = hidden[1:] @ weights['out'] + weights['output']
    log_probs = scores - logsumexp(scores, axis=-1, keepdims=True)
    error = np.exp(log_probs)
    ix = np.arange(n)[:, None], np.arange(size)[None, :]
    error[*ix, y] -= 1
    error *= active[:, :, None]
    # Penalize attempted edits that the executor rejected, without assuming
    # every unobserved alternative is wrong.
    chosen = scores[*ix, y][:, :, None]
    differences = np.clip(scores - chosen, -15, 15)
    failed = negatives * 0.5 / np.maximum(1, negatives.sum(axis=-1, keepdims=True))
    penalty = failed * (1/(1+np.exp(-differences)))
    penalty[*ix, y] -= penalty.sum(axis=-1)
    error = (error+penalty) / active.sum()
    grad = {key: np.zeros_like(value) for key, value in weights.items()}
    incoming = np.zeros_like(hidden[0])
    for step in range(n-1, -1, -1):
        output = error[step]
        grad['out'] += hidden[step+1].T @ output
        grad['output'] += output.sum(axis=0)
        state_error = (output @ weights['out'].T + incoming) * (1-hidden[step+1]**2)
        grad['in'] += x[step].T @ state_error
        grad['state'] += hidden[step].T @ state_error
        grad['bias'] += state_error.sum(axis=0)
        incoming = state_error @ weights['state'].T
    return grad


def fit(traces, root_only=False, seed=133, epochs=20, hidden=48):
    if not traces:
        raise ValueError('No valid policy training traces')
    random = np.random.default_rng(seed)
    width = traces[0][0].shape[-1]
    weights = {
        'in': random.normal(0, 1/np.sqrt(width), (width, hidden)).astype(np.float32),
        'state': random.normal(0, 0.35/np.sqrt(hidden), (hidden, hidden)).astype(np.float32),
        'out': random.normal(0, 0.1, (hidden, len(OPERATIONS))).astype(np.float32),
        'bias': np.zeros(hidden, np.float32),
        'output': np.zeros(len(OPERATIONS), np.float32),
    }
    mean = {key: np.zeros_like(value) for key, value in weights.items()}
    square = {key: np.zeros_like(value) for key, value in weights.items()}
    t = 0
    for _ in range(epochs):
        order = random.permutation(len(traces))
        for first in range(0, len(order), 48):
            xs = [traces[i] for i in order[first:first+48]]
            grad = gradients(weights, *batch(xs))
            t += 1
            for key, value in weights.items():
                mean[key] = 0.9*mean[key] + 0.1*grad[key]
                square[key] = 0.999*square[key] + 0.001*grad[key]**2
                value -= 0.0025 * (mean[key]/(1-0.9**t)) / (np.sqrt(square[key]/(1-0.999**t)) + 1e-7)
    return Policy(weights, root_only)
