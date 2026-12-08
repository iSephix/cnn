"""Replay exported neural concept cards on new input grids."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from rc28.predict import read

from .fields import embed_roles, frame
from .geometry import View
from .network import Network
from .predict import Config, action_mask, palette


def execute(card, grid):
    if card['version'] != 1:
        raise ValueError('Unsupported neural concept card')
    value = np.asarray(grid, dtype=np.int16)
    spec = card['view']
    planes = View(spec['kind'], tuple(spec['parameter'])).project(value)
    if planes is None:
        raise ValueError('This input does not match the scene view')
    colors = tuple(dict.fromkeys(tuple(card['colors']) + palette([value, *planes])))
    config = Config(**card['config'])
    source = frame(planes[0], colors, config.background, config.relational,
                   guide=planes[1] if len(planes) > 1 else None, compact=config.compact)
    source = embed_roles(source, np.asarray(card['roles'], dtype=np.float32))
    network = Network(np.asarray(card['weights'], dtype=np.float32), config.hidden, 0)
    return network.predict(source, action_mask(source, config)).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('card', type=Path)
    parser.add_argument('input', type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        output = execute(read(args.card), read(args.input))
    print(json.dumps(output, separators=(',', ':')))


if __name__ == '__main__':
    main()
