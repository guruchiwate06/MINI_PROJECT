"""Label-blind selection of separated referrals on ordered chainage."""

from bisect import bisect_left, bisect_right
from itertools import accumulate
from math import isfinite
from random import Random


def check_geometry(positions, budget, separation):
    if not isinstance(budget, int) or budget < 1:
        raise ValueError("Budget must be a positive integer")
    if not isfinite(separation) or separation < 0:
        raise ValueError("Separation must be finite and nonnegative")
    if not all(map(isfinite, positions)) or any(a >= b for a, b in zip(positions, positions[1:])):
        raise ValueError("Positions must be finite, strictly increasing and unique")


def better(current, proposed):
    """Prefer the higher objective and break exact ties toward earlier positions."""
    if current is None:
        return proposed
    if proposed is None:
        return current
    return min((current, proposed), key=lambda option: (-option[0], option[1]))


def ordered_optimum(positions, budget, separation, weight):
    """Find the best ordered list at the greatest feasible cardinality up to budget.

    weight(rank, index) is an additive utility for placing candidate index at
    zero-based rank. The rank dependence also supports the spatial baseline.
    """
    check_geometry(positions, budget, separation)
    previous = [bisect_left(positions, x - separation, 0, i) for i, x in enumerate(positions)]
    row = [(0.0, ())] * (len(positions) + 1)
    last_feasible = row[-1]
    for rank in range(budget):
        next_row = [None]
        for i, predecessor in enumerate(previous):
            include = row[predecessor]
            if include is not None:
                utility = weight(rank, i)
                if not isfinite(utility):
                    raise ValueError("The selection utility must be finite")
                include = include[0] + utility, (*include[1], i)
            next_row.append(better(next_row[-1], include))
        if next_row[-1] is None:
            break
        row = next_row
        last_feasible = row[-1]
    return last_feasible[1]


def exact_additive(positions, scores, budget, separation):
    if len(positions) != len(scores) or not all(map(isfinite, scores)):
        raise ValueError("Expected a finite score per candidate")
    return ordered_optimum(positions, budget, separation, lambda rank, i: scores[i])


def greedy(positions, scores, budget, separation):
    check_geometry(positions, budget, separation)
    if len(positions) != len(scores) or not all(map(isfinite, scores)):
        raise ValueError("Expected a finite score per candidate")
    chosen = []
    for i in sorted(range(len(scores)), key=lambda i: (-scores[i], positions[i])):
        if all(abs(positions[i] - positions[j]) > separation for j in chosen):
            chosen.append(i)
            if len(chosen) == budget:
                break
    return tuple(sorted(chosen))


class FeasibleSubsets:
    """Count and sample all size-k separated sets without rejection or score access."""

    def __init__(self, positions, budget, separation):
        check_geometry(positions, budget, separation)
        self.size = len(positions)
        self.next = [bisect_right(positions, x + separation, i + 1) for i, x in enumerate(positions)]
        self.counts = [[1] * (self.size + 1)]
        for k in range(1, budget + 1):
            row = [0] * (self.size + 1)
            previous = self.counts[-1]
            for i in range(self.size - 1, -1, -1):
                row[i] = row[i + 1] + previous[self.next[i]]
            if row[0] == 0:
                break
            self.counts.append(row)
        self.cardinality = len(self.counts) - 1

    def unrank(self, rank):
        k = self.cardinality
        if not 0 <= rank < self.counts[k][0]:
            raise ValueError("Subset rank out of range")
        result = []
        i = 0
        while k:
            include_count = self.counts[k - 1][self.next[i]]
            if rank < include_count:
                result.append(i)
                i = self.next[i]
                k -= 1
            else:
                rank -= include_count
                i += 1
        return tuple(result)

    def draw(self, count, seed):
        generator = Random(seed)
        total = self.counts[self.cardinality][0]
        for _ in range(count):
            yield self.unrank(generator.randrange(total))


def uniform_spatial(positions, support_widths, budget, separation, feasible_count):
    """Place referrals near mid-quantiles of observed length, skipping unsupported gaps."""
    if (len(positions) != len(support_widths)
            or not all(isfinite(w) and w > 0 for w in support_widths)):
        raise ValueError("Expected a positive support width per candidate")
    if not feasible_count:
        return ()
    ends = tuple(accumulate(support_widths))
    midpoints = tuple(end - width / 2 for end, width in zip(ends, support_widths, strict=True))
    targets = [(rank + 0.5) * ends[-1] / feasible_count for rank in range(feasible_count)]
    return ordered_optimum(positions, budget, separation, lambda rank, i: -abs(midpoints[i] - targets[rank]))


def marginal_coverage(positions, scores, components, budget, separation, radius):
    """Greedily cover previously uncovered scores within the same support component."""
    check_geometry(positions, budget, separation)
    if (len(positions) != len(scores) or len(scores) != len(components)
            or not all(isfinite(s) and s >= 0 for s in scores)
            or not isfinite(radius) or radius < 0):
        raise ValueError("Invalid coverage geometry or nonnegative score mass")
    neighborhoods = [
        set(j for j in range(bisect_left(positions, x - radius), bisect_right(positions, x + radius))
            if components[j] == components[i])
        for i, x in enumerate(positions)
    ]
    chosen = []
    available = list(range(len(positions)))
    seen = set()
    while available and len(chosen) < budget:
        winner = min(available, key=lambda i: (-sum(scores[j] for j in sorted(neighborhoods[i] - seen)), i))
        chosen.append(winner)
        seen |= neighborhoods[winner]
        available = [i for i in available if abs(positions[i] - positions[winner]) > separation]
    return tuple(sorted(chosen))


def ordered_match(referrals, targets, tolerance):
    """Independent recurrence for cardinality and minimum error on a line."""
    if (not isfinite(tolerance) or tolerance < 0
            or not all(map(isfinite, referrals)) or not all(map(isfinite, targets))):
        raise ValueError("Matching requires finite coordinates and nonnegative tolerance")
    if len(set(referrals)) != len(referrals):
        raise ValueError("Fixed referral matching requires unique physical coordinates")
    targets = sorted(targets)
    row = [(0, 0.0)] * (len(targets) + 1)
    for location in sorted(referrals):
        current = [(0, 0.0)]
        for j, target in enumerate(targets):
            best = max(row[j + 1], current[-1])
            error = abs(location - target)
            if error <= tolerance:
                hits, negative_error = row[j]
                best = max(best, (hits + 1, negative_error - error))
            current.append(best)
        row = current
    hits, neg_error = row[-1]
    return hits, -neg_error
