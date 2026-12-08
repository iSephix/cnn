"""Counterexample-driven, bounded neural program synthesis."""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from time import process_time

import numpy as np

from .evidence import observe, output_shape_hint
from .goals import render_targets
from .policy import inputs
from .programs import INDEX, OPERATIONS, bind_colors, can_apply, edit, make_task


@dataclass
class Node:
    path: tuple
    scenes: tuple
    evidence: object
    hidden: object = None
    prior: float = 0


def fingerprint(scenes):
    return tuple((state.parse, state.grid.shape, state.grid.tobytes()) for state in scenes)


def fixed_policy(node):
    """An explicit, task-agnostic baseline used when a neural proposer is absent."""
    table = {'crop': .09, 'orient': .08, 'panels': .075, 'parse': .065, 'take': .12,
             'retain': .09, 'scale': .07, 'tile': .065, 'mirror': .07, 'compress': .05,
             'outline': .09, 'holes': .09, 'bridge': .055, 'color': .055}
    return np.array([table.get(op[0], .015) for op in OPERATIONS])


def open_plan(record, depth):
    path = tuple(tuple(op) for op in record)
    if not 0 < len(path) <= depth or any(op not in INDEX for op in path):
        raise ValueError('Adviser programs must use supported edits and respect the depth limit')
    return path


def infer(task, policy=None, cards=(), advisory=(), budget=128, depth=6, feedback=True,
          proposal_only=False, deadline=None, intermediate=0):
    if budget < 1 or depth < 1:
        raise ValueError('Expected positive search limits')
    scenes, targets = make_task(task)
    n = len(targets)
    root = observe(scenes, targets)
    first = Node((), scenes, root)
    agenda = []
    ticket = count()
    seen = {fingerprint(scenes)}
    found = {}
    shortlist = {}
    worked = 0
    vote_order = []
    output_goals = list(render_targets(targets)) if not proposal_only else [((), targets)]

    def distance(current):
        return min(sum(abs(size-expected) / max(size, expected) for scene, target in zip(current, latent)
                       for size, expected in zip(scene.grid.shape, target.shape)) / (2*n) + .025*len(suffix)
                   for suffix, latent in output_goals)

    def queue(node):
        if len(node.path) >= depth:
            return
        if policy:
            view = root if policy.root_only or not feedback else node.evidence
            hidden, scores = policy.step(inputs(view, node.path[-1] if node.path else None, len(node.path)),
                                         node.hidden)
        else:
            hidden, scores = None, fixed_policy(node)
        visible = node.evidence if feedback else root
        if feedback:
            shape_cost = distance(node.scenes)
        else:
            shape_cost = root.shape_error
        # Incorrect partial programs still compete for expansion.
        base = -shape_cost * .54 - visible.pixel_error * .07 - .058 * len(node.path)
        moves = [(op,) for op in OPERATIONS if can_apply(op, node.scenes)]
        known = set(moves)
        for card in cards:
            if len(card.pattern) > depth-len(node.path):
                continue
            for path in card.instantiate(scores, limit=2):
                if path not in known and can_apply(path[0], node.scenes):
                    known.add(path)
                    moves.append(path)
        for path in moves:
            op = path[0]
            advantage = max(output_shape_hint(node.scenes, latent, op) - .025*len(suffix)
                            for suffix, latent in output_goals) if feedback else 0
            rank = base + 1.65 * scores[INDEX[op]] + advantage
            if len(path) > 1:
                rank += .10
            heappush(agenda, (-rank, next(ticket), node, path, hidden, float(scores[INDEX[op]])))

    def repair(path, prefixes, shape_failure, offset=0):
        # A bad whole program supplies a counterexample for each suffix edit.
        # Reuse the already executed prefix and try typed replacements first.
        for index, (current, hidden) in enumerate(prefixes, start=offset):
            original = path[index]
            prefix = path[:index]
            start = Node(prefix, current, observe(current, targets), hidden, 0)
            changes_dimensions = original[0] in ('orient', 'tile', 'scale', 'mirror', 'panels')
            base = -1.5 if shape_failure and changes_dimensions else -.85
            for alternate in OPERATIONS:
                if alternate == original or alternate[0] != original[0]:
                    continue
                if can_apply(alternate, current):
                    remaining = (alternate,) + path[index+1:]
                    heappush(agenda, (base, next(ticket), start, remaining, hidden, .2))

    def retain(node):
        nonlocal worked
        for suffix, latent in output_goals:
            if len(node.path)+len(suffix) > depth or worked+len(suffix) > budget:
                continue
            table = bind_colors(node.scenes[:n], latent)
            if table is None:
                continue
            out = node.scenes[n:]
            for step in suffix:
                worked += 1
                out = tuple(edit(state, step) for state in out)
                if any(gen is None for gen in out):
                    break
            if any(state is None for state in out):
                continue
            grids = tuple(tuple(map(tuple, table[state.grid].tolist())) for state in out)
            cost = len(node.path)+len(suffix) + float(np.count_nonzero(table != np.arange(10))) / 10
            path = node.path+suffix
            key = (cost, -node.prior, repr(path))
            if grids not in found or key < found[grids][0]:
                found[grids] = key, dict(program=path, palette=table.tolist(),
                                         grids=[[list(row) for row in grid] for grid in grids], cost=cost)

    if not proposal_only:
        retain(first)
        queue(first)
    for record in advisory:
        path = open_plan(record, depth)
        vote_order.append(path)
        heappush(agenda, (-3, next(ticket), first, path, None, 1.0))

    while agenda and worked < budget:
        if deadline is not None and process_time() >= deadline:
            break
        _, _, parent, path, hidden, proposal_score = heappop(agenda)
        if worked + len(path) > budget:
            continue
        current = parent.scenes
        walked = parent.path
        state = hidden
        is_seed = not proposal_only and not walked and path in vote_order
        prefixes = []
        for index, step in enumerate(path):
            if policy and index:
                evidence = root if policy.root_only or not feedback else observe(current, targets)
                state, _ = policy.step(inputs(evidence, walked[-1] if walked else None, len(walked)), state)
            if is_seed:
                prefixes.append((current, state))
            # Charge each executed primitive, including failed attempts.
            worked += 1
            updated = tuple(edit(scene, step) for scene in current)
            if any(scene is None for scene in updated):
                current = None
                break
            current = updated
            walked += (step,)
        if deadline is not None and process_time() >= deadline:
            break
        if current is None:
            if is_seed:
                repair(path, prefixes[-1:], shape_failure=True, offset=len(prefixes)-1)
            continue
        evidence = observe(current, targets)
        if is_seed and (not evidence.exact_shapes or evidence.pixel_error > 0):
            repair(path, prefixes, not evidence.exact_shapes)
        key = fingerprint(current)
        if key in seen and not proposal_only:
            continue
        seen.add(key)
        node = Node(walked, current, evidence, state,
                    parent.prior + proposal_score / max(1, len(path)))
        if intermediate and evidence.exact_shapes and evidence.pixel_error:
            stamp = tuple((scene.grid.shape, scene.grid.tobytes()) for scene in current)
            value = (evidence.pixel_error+.018*len(walked), len(walked), repr(walked))
            if stamp not in shortlist or value < shortlist[stamp][0]:
                shortlist[stamp] = value, node
        retain(node)
        if not proposal_only:
            queue(node)
    if proposal_only:
        ordered = sorted(found.values(), key=lambda row: vote_order.index(row[1]['program']))
    else:
        ordered = sorted(found.values(), key=lambda item: item[0])
    report = {'candidates': [result for _, result in ordered[:32]], 'primitives': worked}
    if intermediate:
        report['intermediate'] = [node for _, node in sorted(shortlist.values(), key=lambda item: item[0])[:intermediate]]
    return report
