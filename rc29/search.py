"""Finite object-program search with exact propagation of displacement constraints."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from time import process_time

import numpy as np

from rc27.concepts import background, components


@dataclass(frozen=True)
class Object:
    color: int
    points: np.ndarray
    footprints: tuple

    @property
    def size(self):
        return len(self.points)


def turn(points, code):
    row, col = points.T
    if code >= 4:
        col = -col
    return np.column_stack(((row, col), (-col, row), (-row, -col), (col, -row))[code % 4])


def objects(grid, bg):
    for part in components(grid, bg, separated=True, diagonal=1):
        points = np.argwhere(part['mask'])
        footprints = []
        for code in range(8):
            rotated = turn(points, code)
            footprints.append(tuple(sorted(map(tuple, (rotated - rotated.min(axis=0)).tolist()))))
        yield Object(int(part['patch'][part['mask']][0]),
                     points + (part['top'], part['left']), tuple(footprints))


@dataclass(frozen=True)
class Scene:
    grid: np.ndarray
    bg: int
    pieces: tuple

    @classmethod
    def read(cls, grid, bg_mode):
        bg = background(grid, bg_mode)
        return cls(grid, bg, tuple(objects(grid, bg)))


@dataclass(frozen=True)
class Spec:
    bg: str
    selector: str
    style: str
    frame: str
    origin_turn: int
    shape_turn: int


@dataclass(frozen=True)
class Program:
    spec: Spec
    shift: tuple


def unique_largest(pieces):
    if not pieces:
        return None
    ranked = sorted(pieces, key=lambda piece: -piece.size)
    return ranked[0] if len(ranked) == 1 or ranked[0].size > ranked[1].size else None


def select(scene, selector):
    if selector == 'all':
        return scene.pieces
    if selector == 'largest':
        piece = unique_largest(scene.pieces)
        return (piece,) if piece is not None else ()
    color = int(selector)
    return tuple(piece for piece in scene.pieces if piece.color == color)


def box_center(points):
    return points.min(axis=0) + points.max(axis=0)


class View:
    """Selected objects and the frame-dependent part of their placements."""

    def __init__(self, scene, selector):
        self.scene = scene
        self.movers = select(scene, selector)
        moved_ids = {id(piece) for piece in self.movers}
        others = [piece for piece in scene.pieces if id(piece) not in moved_ids]
        pivot = unique_largest(others)
        self.centers = {
            'canvas': np.array(scene.grid.shape) - 1,
            'content': box_center(np.concatenate([piece.points for piece in scene.pieces]))
                       if scene.pieces else None,
            'pivot': box_center(pivot.points) if pivot is not None else None,
        }
        self.origins = {}
        self.cleared = scene.grid.copy()
        for mover in self.movers:
            self.cleared[tuple(mover.points.T)] = scene.bg

    def placement(self, frame, code):
        key = frame, code
        if key in self.origins:
            return self.origins[key]
        center = self.centers.get(frame)
        if not self.movers or (frame != 'local' and center is None):
            return None
        positions = []
        for piece in self.movers:
            if frame == 'local':
                base = piece.points.min(axis=0)
            else:
                transformed = turn(2 * piece.points - center, code) + center
                if np.any(transformed % 2):
                    return None
                base = transformed.min(axis=0) // 2
            positions.append(tuple(base.tolist()))
        value = tuple(positions)
        self.origins[key] = value
        return value


class Witnesses:
    """Cache exact occurrences of a colored footprint on one target grid."""

    def __init__(self, target):
        self.target = target
        self.colors = {int(color): np.argwhere(target == color) for color in np.unique(target)}
        self.cache = {}

    def origins(self, color, footprint):
        key = color, footprint
        if key not in self.cache:
            locations = self.colors.get(color)
            if locations is None:
                self.cache[key] = ()
            else:
                points = np.array(footprint)
                starts = locations - points[0]
                h, w = self.target.shape
                low = starts + points.min(axis=0)
                high = starts + points.max(axis=0)
                inside = ((low >= 0) & (high < (h, w))).all(axis=1)
                starts = starts[inside]
                cells = starts[:, None, :] + points
                matches = (self.target[cells[:, :, 0], cells[:, :, 1]] == color).all(axis=1)
                self.cache[key] = tuple(map(tuple, starts[matches].tolist()))
        return self.cache[key]


def render(view, bases, spec, shift):
    output = (view.cleared if spec.style == 'move' else view.scene.grid).copy()
    h, w = output.shape
    for piece, (r, c) in zip(view.movers, bases):
        points = np.array(piece.footprints[spec.shape_turn]) + (r + shift[0], c + shift[1])
        if np.any(points < 0) or np.any(points >= (h, w)):
            return None
        indices = tuple(points.T)
        if np.any(output[indices] != view.scene.bg):
            return None
        output[indices] = piece.color
    return output


def census(grid):
    return np.bincount(grid.ravel(), minlength=10)


class Problem:
    """The same grammar, target facts and verifier are shared across search modes."""

    def __init__(self, train, bg_modes=('zero', 'dominant')):
        self.targets = [np.asarray(pair['output'], dtype=np.int16) for pair in train]
        self.inputs = [np.asarray(pair['input'], dtype=np.int16) for pair in train]
        self.witnesses = []
        self.views = {}
        self.templates = []
        if not self.targets or any(x.shape != y.shape for x, y in zip(self.inputs, self.targets)):
            return
        if all(np.array_equal(x, y) for x, y in zip(self.inputs, self.targets)):
            return
        for bg_mode in bg_modes:
            self.add_templates(bg_mode)
        if self.templates:
            self.witnesses = [Witnesses(target) for target in self.targets]

    def add_templates(self, bg_mode):
        scenes = [Scene.read(grid, bg_mode) for grid in self.inputs]
        if any(not scene.pieces or len(scene.pieces) > 24 for scene in scenes):
            return
        differences = [census(target) - census(scene.grid)
                       for scene, target in zip(scenes, self.targets)]
        common_colors = set.intersection(*(set(int(p.color) for p in scene.pieces) for scene in scenes))
        for selector in ('all', 'largest', *map(str, sorted(common_colors))):
            views = [View(scene, selector) for scene in scenes]
            if any(not view.movers for view in views):
                continue
            self.views[bg_mode, selector] = views
            for style in ('move', 'copy'):
                if not all(conserved(view, delta, target, style)
                           for view, delta, target in zip(views, differences, self.targets)):
                    continue
                frames = [('local', 0)]
                frames.extend((frame, code) for frame in ('canvas', 'content', 'pivot')
                              if all(view.centers[frame] is not None for view in views)
                              for code in range(1, 8))
                self.templates.extend(Spec(bg_mode, selector, style, frame, code, shape_turn)
                                      for (frame, code), shape_turn in product(frames, range(8)))


def conserved(view, delta, target, style):
    fixed = view.cleared if style == 'move' else view.scene.grid
    occupied = fixed != view.scene.bg
    if not np.array_equal(fixed[occupied], target[occupied]):
        return False
    if style == 'move':
        return not np.any(delta)
    counts = np.zeros(10, dtype=int)
    for piece in view.movers:
        counts[piece.color] += piece.size
    counts[view.scene.bg] -= counts.sum()
    return np.array_equal(counts, delta)


def displacement_constraint(witnesses, footprint, color, base):
    r, c = base
    return {(row - r, col - c) for row, col in witnesses.origins(color, footprint)}


def shifts(problem, spec, bases, views, mode):
    """The first witness seeds forward search. Propagation intersects all witnesses."""
    checks = 0
    domains = []
    for witnesses, view, positions in zip(problem.witnesses, views, bases):
        for piece, base in zip(view.movers, positions):
            domain = displacement_constraint(witnesses, piece.footprints[spec.shape_turn],
                                             piece.color, base)
            checks += 1
            if mode == 'forward' or not domain:
                return domain, checks
            domains.append(domain)
    domains.sort(key=len)
    # Constrain the shared shift using the tightest observation first.
    feasible = domains[0]
    for domain in domains[1:]:
        feasible &= domain
        if not feasible:
            break
    return feasible, checks


def order(spec):
    complexity = int(spec.frame != 'local') + int(spec.shape_turn != 0)
    return complexity, spec.bg != 'zero', spec.selector != 'all', spec.frame, spec.origin_turn, spec.shape_turn


@dataclass
class SearchResult:
    programs: list
    complete: bool
    work: int
    support_checks: int
    render_checks: int
    first_fit_work: int | None


def search(problem, mode='constraint', budget=6000, cards=(), deadline=None):
    if budget < 1:
        raise ValueError('Search budget must be positive')
    if mode not in ('forward', 'constraint', 'learned'):
        raise ValueError('Unknown search mode')
    template_cards = [card for card in cards if card.stage == 'template'] if mode == 'learned' else []
    shift_cards = [card for card in cards if card.stage == 'shift'] if mode == 'learned' else []
    templates = sorted(problem.templates, key=lambda spec: (
        -sum(card.support for card in template_cards if card.matches(spec)), *order(spec),
    ))
    programs = []
    work = support_checks = render_checks = 0
    first_fit_work = None
    for spec in templates:
        if work >= budget or (deadline is not None and process_time() >= deadline):
            return SearchResult(programs, False, work, support_checks, render_checks, first_fit_work)
        work += 1
        views = problem.views[spec.bg, spec.selector]
        bases = [view.placement(spec.frame, spec.origin_turn) for view in views]
        if any(base is None for base in bases):
            continue
        feasible, used = shifts(problem, spec, bases, views, mode)
        support_checks += used
        ordered_shifts = sorted(feasible, key=lambda shift: (
            -sum(card.support for card in shift_cards if card.matches(shift)),
            abs(shift[0]) + abs(shift[1]), shift,
        ))
        for shift in ordered_shifts:
            if work >= budget or (deadline is not None and process_time() >= deadline):
                return SearchResult(programs, False, work, support_checks, render_checks, first_fit_work)
            work += 1
            render_checks += 1
            fits = all(np.array_equal(render(view, base, spec, shift), target)
                       for view, base, target in zip(views, bases, problem.targets))
            if deadline is not None and process_time() >= deadline:
                return SearchResult(programs, False, work, support_checks, render_checks, first_fit_work)
            if fits:
                programs.append(Program(spec, shift))
                if first_fit_work is None:
                    first_fit_work = work
    complete = deadline is None or process_time() < deadline
    return SearchResult(programs, complete, work, support_checks, render_checks, first_fit_work)


def predictions(result, inputs):
    """Partition executable hypotheses by their complete query outputs."""
    views = {}
    groups = defaultdict(list)
    undefined = 0
    for program in result.programs:
        spec = program.spec
        key = spec.bg, spec.selector
        if key not in views:
            views[key] = [View(Scene.read(grid, spec.bg), spec.selector) for grid in inputs]
        outputs = []
        for view in views[key]:
            base = view.placement(spec.frame, spec.origin_turn)
            output = render(view, base, spec, program.shift) if base is not None else None
            if output is None:
                undefined += 1
                break
            outputs.append(tuple(map(tuple, output.tolist())))
        else:
            groups[tuple(outputs)].append(program)
    return groups, undefined


def consensus(result, inputs):
    if not result.complete:
        return None
    groups, undefined = predictions(result, inputs)
    if len(groups) != 1 or undefined:
        return None
    return next(iter(groups))
