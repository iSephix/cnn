"""Synthesize grid programs whose objects can be parsed as intervals."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby, product


@dataclass(frozen=True)
class Region:
    start: int
    stop: int
    pixels: tuple

    @property
    def width(self):
        return self.stop - self.start

    @property
    def color(self):
        counts = Counter(self.pixels)
        counts.pop(0, None)
        return counts.most_common(1)[0][0]


PARSERS = {'run': 0, 'foreground': 1, 'envelope': 2, 'pairs': 2}
SELECTORS = {'all': 0, 'longest': 1, 'shortest': 1, 'unanchored': 1}


@lru_cache(maxsize=2048)
def regions(row, parser):
    def region(start, stop):
        return Region(start, stop, row[start:stop])
    if parser in ('run', 'foreground'):
        ret = []
        start = 0
        key = (lambda color: color) if parser == 'run' else bool
        for color, cells in groupby(row, key):
            stop = start + sum(1 for _ in cells)
            if color:
                ret.append(region(start, stop))
            start = stop
        return tuple(ret)
    foreground = regions(row, 'foreground')
    if not foreground:
        return ()
    if parser == 'envelope':
        return (region(foreground[0].start, foreground[-1].stop),)
    if len(foreground) % 2:
        return None
    return tuple(region(left.start, right.stop)
                 for left, right in zip(foreground[::2], foreground[1::2]))


def select(parts, selector):
    if selector == 'all' or not parts:
        return parts
    if selector == 'unanchored':
        # The landmark is the unique singleton, independent of palette.
        singles = [part for part in parts if part.width == 1]
        if len(singles) != 1:
            return None
        return tuple(part for part in parts if part is not singles[0])
    width = max if selector == 'longest' else min
    selected_width = width(part.width for part in parts)
    return tuple(part for part in parts if part.width == selected_width)


def stamp(row, objects, placements):
    output = list(row)
    for obj in objects:
        output[obj.start:obj.stop] = [0] * obj.width
    for start, pixels in placements:
        stop = start + len(pixels)
        if not 0 <= start <= stop <= len(row) or any(output[start:stop]):
            return None
        output[start:stop] = pixels
    return tuple(output)


def edit(obj, operation, delta):
    if operation == 'remove':
        return obj.start, ()
    if operation == 'solid':
        return obj.start, (obj.color,) * obj.width
    if operation == 'hollow':
        pixels = (obj.color,) + (0,) * max(0, obj.width - 2)
        return obj.start, (pixels + (obj.color,) if obj.width > 1 else pixels)
    if operation == 'reverse':
        return obj.start, obj.pixels[::-1]
    return obj.start + delta, obj.pixels


def landmark_placement(obj, anchor, operation, delta):
    gap = max(anchor.start-obj.stop, obj.start-anchor.stop)
    if gap < 0:
        return None
    right = anchor.start >= obj.stop
    if operation == 'toward':
        move = min(gap, delta) if delta else gap
        return obj.start + (move if right else -move), obj.pixels
    if operation == 'reflect':
        return anchor.start + anchor.stop - obj.stop, obj.pixels[::-1]
    if operation == 'extend':
        start = obj.start if right else anchor.stop
        stop = anchor.start if right else obj.stop
        return start, (obj.color,) * (stop - start)
    # Use another object's width while preserving each recipient's paint.
    width = anchor.width
    start = obj.start + (obj.width - width) // 2 + delta
    return start, (obj.color,) * width


def paint_feature(part, field, parts):
    if field == 'width':
        return part.width
    if field == 'parity':
        return part.width % 2
    if field == 'largest':
        return int(part.width == max(p.width for p in parts))
    if field == 'smallest':
        return int(part.width == min(p.width for p in parts))
    return part.color


@dataclass(frozen=True)
class Program:
    parser: str
    selector: str
    operation: str
    argument: int | str = 0
    palette: tuple = ()

    @property
    def complexity(self):
        operation = {'identity': 0, 'reverse_all': 1, 'remove': 1, 'solid': 1, 'hollow': 1,
                     'reverse': 1, 'shift': 2, 'toward': 2, 'reflect': 2,
                     'extend': 2, 'match_width': 2, 'paint': 2}[self.operation]
        return (PARSERS[self.parser] + SELECTORS[self.selector] + operation + len(self.palette)
                + int(self.operation == 'paint' and self.argument != 'parity')
                + int(self.operation in ('toward', 'match_width') and self.argument != 0)
                + (abs(self.argument).bit_length() if self.operation == 'shift' else 0))

    def apply(self, row):
        if self.operation == 'identity':
            return row
        if self.operation == 'reverse_all':
            return row[::-1]
        parts = regions(row, self.parser)
        if parts is None:
            return None
        if not parts:
            return row
        movers = select(parts, self.selector)
        if movers is None:
            return None
        if self.operation == 'paint':
            palette = dict(self.palette)
            spots = []
            for part in movers:
                feature = paint_feature(part, self.argument, parts)
                if feature not in palette:
                    return None
                color = palette[feature]
                spots.append((part.start, part.pixels if color is None else (color,) * part.width))
        elif self.operation in ('toward', 'reflect', 'extend', 'match_width'):
            if self.operation == 'match_width':
                anchor = select(parts, 'longest')
                if len(anchor) != 1 or len(parts) < 2:
                    return None
                movers = tuple(part for part in parts if part is not anchor[0])
            else:
                anchor = tuple(part for part in parts if part not in movers)
                if len(anchor) != 1 or not movers:
                    return None
            spots = [landmark_placement(part, anchor[0], self.operation, self.argument)
                     for part in movers]
            if any(spot is None for spot in spots):
                return None
        else:
            spots = [edit(part, self.operation, self.argument) for part in movers]
        return stamp(row, movers, spots)


def fit_palette(examples, parser, selector, field):
    choices = {}
    for row, output in examples:
        parts = regions(row, parser)
        active = select(parts, selector) if parts is not None else None
        if active is None:
            return None
        for part in active:
            values = output[part.start:part.stop]
            options = {values[0]} if len(set(values)) == 1 else set()
            if values == part.pixels:
                options.add(None)
            key = paint_feature(part, field, parts)
            choices[key] = choices.get(key, options) & options
            if not choices[key]:
                return None
    if not choices:
        return None
    return tuple((key, None if None in values else next(iter(values)))
                 for key, values in sorted(choices.items()))


def programs(examples, parsing):
    yield Program('run', 'all', 'identity')
    yield Program('run', 'all', 'reverse_all')
    for parser, selector in product(parsing, ('all', 'longest', 'shortest')):
        for operation in ('remove', 'solid', 'hollow', 'reverse'):
            yield Program(parser, selector, operation)
        if parser in ('run', 'foreground', 'envelope'):
            for delta in range(-5, 6):
                if delta:
                    yield Program(parser, selector, 'shift', delta)
        for field in ('largest', 'smallest', 'parity', 'width', 'color'):
            palette = fit_palette(examples, parser, selector, field)
            if palette:
                yield Program(parser, selector, 'paint', field, palette)
    for parser in ('run', 'foreground'):
        if parser not in parsing:
            continue
        for operation in ('reflect', 'extend'):
            yield Program(parser, 'unanchored', operation)
        for delta in (0, 1, 2, 3):
            yield Program(parser, 'unanchored', 'toward', delta)
        for delta in (-1, 0, 1, 2):
            yield Program(parser, 'all', 'match_width', delta)


def lines(grid, axis):
    return tuple(map(tuple, grid if axis == 'row' else zip(*grid)))


def execute(grid, axis, program):
    predicted = [program.apply(row) for row in lines(grid, axis)]
    if any(row is None for row in predicted):
        return None
    return tuple(predicted if axis == 'row' else zip(*predicted))


def infer(train, inputs, multi=True, axis='row'):
    """Fit the parse choice and program from labeled demonstrations."""
    if any(len(x) != len(y) or len(x[0]) != len(y[0]) for x, y in train):
        return {}
    examples = tuple((before, after) for x, y in train
                     for before, after in zip(lines(x, axis), lines(y, axis)))
    # Test the most informative lines first. Identical empty lines offer no discrimination.
    examples = tuple(sorted(examples, key=lambda pair: pair[0] == pair[1]))
    grouped = {}
    parsing = tuple(PARSERS) if multi else ('run',)
    for program in programs(examples, parsing):
        if any(program.apply(before) != after for before, after in examples):
            continue
        values = tuple(execute(grid, axis, program) for grid in inputs)
        if any(value is None for value in values):
            continue
        if values not in grouped or program.complexity < grouped[values].complexity:
            grouped[values] = program
    return grouped
