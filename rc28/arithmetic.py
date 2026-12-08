"""Recover positive integer bases from equalities between sparse monomial sums."""
from collections import Counter
from dataclasses import dataclass
from math import gcd, isqrt


def add(left, right):
    result = Counter(left)
    result.update(right)
    return {degree: coefficient for degree, coefficient in result.items() if coefficient}


def multiply(left, right):
    result = Counter()
    for i, a in left.items():
        for j, b in right.items():
            result[i + j] += a * b
    return dict(result)


def power(polynomial, exponent):
    result = {0: 1}
    while exponent:
        if exponent & 1:
            result = multiply(result, polynomial)
        exponent >>= 1
        if exponent:
            polynomial = multiply(polynomial, polynomial)
    return result


@dataclass(frozen=True)
class Equation:
    """Terms are triples (coefficient, exponent of p, exponent of q)."""
    terms: tuple[tuple[int, int, int], ...]

    def normalize(self):
        combined = Counter()
        for coefficient, a, b in self.terms:
            if min(a, b) < 0:
                raise ValueError('Expected nonnegative exponents')
            combined[a, b] += coefficient
        entries = [(c, a, b) for (a, b), c in combined.items() if c]
        if not entries:
            return Equation(())
        factor = gcd(*(c for c, _, _ in entries))
        min_a = min(a for _, a, _ in entries)
        min_b = min(b for _, _, b in entries)
        # Both bases are positive, so dividing by this monomial preserves the sign.
        return Equation(tuple(sorted((c // factor, a - min_a, b - min_b) for c, a, b in entries)))

    def evaluate(self, p, q):
        return sum(c * p**a * q**b for c, a, b in self.terms)

    def swapped(self):
        return Equation(tuple((c, b, a) for c, a, b in self.terms))

    def isolate_q(self):
        q_terms = [(c, a, b) for c, a, b in self.terms if b]
        if len(q_terms) != 1 or q_terms[0][1:] != (0, 1):
            return None
        coefficient = q_terms[0][0]
        sign = 1 if coefficient > 0 else -1
        return abs(coefficient), {a: -sign * c for c, a, b in self.terms if b == 0}

    def substitute_q(self, denominator, numerator):
        """Clear denominators in this equation after q = numerator(p) / denominator."""
        degree = max((b for _, _, b in self.terms), default=0)
        result = {}
        powers = {b: power(numerator, b) for b in {b for _, _, b in self.terms}}
        for c, a, b in self.terms:
            scale = c * denominator**(degree - b)
            shifted = {a + i: scale * value for i, value in powers[b].items()}
            result = add(result, shifted)
        return result


def univariate_value(polynomial, value, modulus=None):
    if modulus is None:
        return sum(c * value**i for i, c in polynomial.items())
    return sum(c * pow(value, i, modulus) for i, c in polynomial.items()) % modulus


def residue_candidates(polynomials, bound):
    """Sieve all roots inside [2, bound], keeping every feasible residue."""
    if not polynomials:
        return range(2, bound + 1)
    modulus = 1
    residues = [0]
    for prime in (5, 7, 11, 13, 17, 19, 23, 29, 31):
        roots = [r for r in range(prime)
                 if all(univariate_value(poly, r, prime) == 0 for poly in polynomials)]
        if len(roots) == prime:
            continue
        if len(roots) * len(residues) > min(bound, 4096):
            continue
        inverse = pow(modulus, -1, prime)
        residues = [merged for low in residues for high in roots
                    if (merged := low + modulus * ((high - low) * inverse % prime)) <= bound]
        modulus *= prime
        if not residues:
            break
    return (value for residue in residues
            for value in range(residue if residue >= 2 else residue + modulus, bound + 1, modulus)
            if value >= 2)


@dataclass(frozen=True)
class Inference:
    bound: int
    solutions: tuple[tuple[int, int], ...]
    strategy: str
    tested: int

    def predict(self, equation):
        """Return the common sign, or None for disagreement or no feasible base."""
        outcomes = {sign(equation.evaluate(*pair)) for pair in self.solutions}
        return next(iter(outcomes)) if len(outcomes) == 1 else None


def reduce_coordinates(equations):
    """Treat a power shared by every exponent of an axis as a new variable."""
    terms = [term for eq in equations for term in eq.terms]
    powers = tuple(gcd(*(term[axis] for term in terms)) or 1 for axis in (1, 2))
    p_power, q_power = powers
    reduced = tuple(Equation(tuple((c, a // p_power, b // q_power) for c, a, b in eq.terms))
                    for eq in equations)
    return reduced, powers


def integer_root(value, degree, bound):
    """Return a base in the search interval only for exact powers."""
    if value < 2:
        return None
    if degree <= 2:
        root = value if degree == 1 else isqrt(value)
        return root if 2 <= root <= bound and root**degree == value else None
    low, high = 2, bound
    while low <= high:
        middle = (low + high) // 2
        trial = middle**degree
        if trial == value:
            return middle
        if trial < value:
            low = middle + 1
        else:
            high = middle - 1
    return None


def infer(equations, bound):
    """Return all ordered bases in [2, bound] satisfying the observations."""
    if bound < 2:
        raise ValueError('Expected a base bound of at least two')
    equations = tuple(eq for eq in (eq.normalize() for eq in equations) if eq.terms)
    reduced, powers = reduce_coordinates(equations)
    tested = 0
    solutions = []
    for swapped in (False, True):
        oriented = tuple(eq.swapped() for eq in reduced) if swapped else reduced
        left_power, right_power = powers[::-1] if swapped else powers
        isolation = next((form for eq in oriented if (form := eq.isolate_q()) is not None), None)
        if isolation is None:
            continue
        denominator, numerator = isolation
        projections = [{degree * left_power: c for degree, c in polynomial.items()} for eq in oriented
                       if (polynomial := eq.substitute_q(denominator, numerator))]
        for p in residue_candidates(projections, bound):
            tested += 1
            q_power, remainder = divmod(univariate_value(numerator, p**left_power), denominator)
            q = integer_root(q_power, right_power, bound) if not remainder else None
            if q is None:
                continue
            pair = (q, p) if swapped else (p, q)
            if all(eq.evaluate(*pair) == 0 for eq in equations):
                solutions.append(pair)
        strategy = 'power-coordinate elimination' if powers != (1, 1) else 'elimination'
        return Inference(bound, tuple(sorted(solutions)), strategy, tested)

    for p in range(2, bound + 1):
        for q in range(2, bound + 1):
            tested += 1
            if all(eq.evaluate(p, q) == 0 for eq in equations):
                solutions.append((p, q))
    return Inference(bound, tuple(solutions), 'enumeration', tested)


def sign(value):
    return int(value > 0) - int(value < 0)


def choose_experiment(hypotheses, experiments, ordered=True):
    """Choose the experiment with the smallest worst-case remaining set."""
    best = None
    best_score = None
    for equation in experiments:
        partitions = {}
        for pair in hypotheses:
            outcome = sign(equation.evaluate(*pair))
            if not ordered:
                outcome = abs(outcome)
            partitions.setdefault(outcome, []).append(pair)
        if len(partitions) < 2:
            continue
        sizes = [len(bucket) for bucket in partitions.values()]
        score = max(sizes), sum(size**2 for size in sizes)
        if best_score is None or score < best_score:
            best, best_score = (equation, partitions), score
    return best


def main():
    import argparse
    from dataclasses import asdict
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='JSON fields: bound, equalities, optional queries')
    args = parser.parse_args()
    task = json.loads(args.input.read_text())
    solve = infer([Equation(tuple(terms)) for terms in task['equalities']], task['bound'])
    result = asdict(solve)
    result['query_signs'] = [solve.predict(Equation(tuple(terms))) for terms in task.get('queries', [])]
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
