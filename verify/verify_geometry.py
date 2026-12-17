"""Deterministic finite checks, not proof premises. Use unoptimized CPython
3.8+ on macOS or Linux (stdlib resource: peak RSS in bytes or KiB respectively).
This second implementation uses the same cubic recurrence as verify.py, not an
independent derivation of it. The cone, other singular mirrors, cusp cycles,
D-finite example and planar flex are auxiliary polynomial fixtures only.
"""

import os

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import itertools
import math
import resource
import sys
from fractions import Fraction


class Polynomial:
    def __init__(self, terms):
        self.terms = {key: value for key, value in terms.items() if value}

    @staticmethod
    def wrap(value):
        return value if isinstance(value, Polynomial) else Polynomial({(): value})

    def __eq__(self, other):
        return self.terms == self.wrap(other).terms

    def __add__(self, other):
        result = self.terms.copy()
        for key, value in self.wrap(other).terms.items():
            result[key] = result.get(key, 0) + value
        return Polynomial(result)

    __radd__ = __add__

    def __neg__(self):
        return Polynomial({key: -value for key, value in self.terms.items()})

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        result = {}
        factors = self.wrap(other).terms
        for left, first in self.terms.items():
            for right, second in factors.items():
                key = tuple(sorted(left + right))
                result[key] = result.get(key, 0) + first * second
        return Polynomial(result)

    __rmul__ = __mul__

    def __pow__(self, exponent):
        assert isinstance(exponent, int) and exponent >= 0
        result = self.wrap(1)
        for step in range(exponent):
            result = result * self
        return result

    def derivative(self, name):
        terms = {}
        for key, value in self.terms.items():
            if name in key:
                index = key.index(name)
                terms[key[:index] + key[index + 1:]] = value * key.count(name)
        return Polynomial(terms)

    def sub(self, **values):
        result = self.wrap(0)
        for key, value in self.terms.items():
            product = self.wrap(value)
            for name in key:
                product *= values.get(name, variable(name))
            result += product
        return result

    def order(self, name):
        return min((key.count(name) for key in self.terms), default=math.inf)

    def coefficient(self, name, power):
        return Polynomial({tuple(symbol for symbol in key if symbol != name): value
                           for key, value in self.terms.items() if key.count(name) == power})


def variable(name):
    return Polynomial({(name,): 1})


def variables(names):
    return tuple(map(variable, names.split()))


def dot(left, right):
    return sum(first * second for first, second in zip(left, right))


def winding_cycles(degree, power):
    """Cycle lengths of a prescribed modular shift, not computed monodromy."""
    unseen = set(range(degree))
    lengths = []
    while unseen:
        start = min(unseen)
        current = start
        length = 0
        while current in unseen:
            unseen.remove(current)
            length += 1
            current = (current + power) % degree
        assert current == start
        lengths.append(length)
    return lengths


def check_singular(form, names, **locus):
    assert form.sub(**locus) == 0
    for name in names:
        assert form.derivative(name).sub(**locus) == 0


def check_closures(dimension):
    axial, weight, param, lead, alpha = variables("z w t lead alpha")
    coordinates = ["x" + str(index) for index in range(1, dimension)]
    horizontal = list(map(variable, coordinates))
    radial = dot(horizontal, horizontal)
    norm = radial + axial ** 2
    quartic = (norm + weight ** 2) ** 2 + axial ** 2 * weight ** 2 - 2 * weight ** 4
    flat = radial * weight ** 2 + axial ** 4 + alpha * axial ** 2 * weight ** 2 - weight ** 4
    cubic = 8 * weight * norm - 8 * weight ** 3 + axial ** 3
    assert quartic.sub(w=0) == norm ** 2
    assert flat.sub(w=0) == axial ** 4
    names = coordinates + ["z", "w"]
    for name in names:
        assert quartic.derivative(name).sub(w=0) == 2 * norm * norm.derivative(name)
        assert cubic.derivative(name).sub(w=0, z=0) == (8 * radial if name == "w" else 0)
    assert cubic.sub(w=0) == axial ** 3
    assert cubic.derivative("z").derivative("z").sub(w=1) == 16 + 6 * axial
    assert cubic.sub(w=1, z=-2) == 8 * radial + 16
    assert cubic.sub(w=1, z=2) == 8 * radial + 32
    check_singular(flat, names, w=0, z=0)
    assert flat.derivative("z").derivative("z").sub(w=1, z=0, alpha=0) == 0
    for mirror in (quartic, flat, cubic):
        assert horizontal[0] * mirror.derivative("x2") == horizontal[1] * mirror.derivative("x1")
    fermat = sum(entry ** 4 for entry in horizontal + [axial]) - weight ** 4
    axis = dict.fromkeys(names, 0)
    axis.update(x1=1, w=1)
    assert fermat.sub(**axis) == 0 and fermat.derivative("x1").sub(**axis) == 4
    for first in coordinates[1:] + ["z"]:
        for second in coordinates[1:] + ["z"]:
            assert fermat.derivative(first).derivative(second).sub(**axis) == 0

    null_left, null_right = variables("U V")
    extra = horizontal[2:]
    null_radial = null_left * null_right + dot(extra, extra)
    null_norm = null_radial + axial ** 2
    affine = (null_norm + 1) ** 2 + axial ** 2 - 2
    discr = affine.coefficient("V", 1) ** 2 - 4 * affine.coefficient("V", 2) * affine.sub(V=0)
    assert discr == 4 * null_left ** 2 * (2 - axial ** 2)
    if dimension == 3:
        assert null_norm.sub(z=0) == null_left * null_right
    else:
        assert null_norm.sub(z=0) == null_left * null_right + extra[0] ** 2
    cone = null_radial - axial ** 2
    null_names = ["U", "V"] + coordinates[2:] + ["z", "w"]
    vertex = dict.fromkeys(null_names, 0)
    vertex["w"] = 1
    check_singular(cone, null_names, **vertex)
    assert cone.sub(**{name: param * variable(name) for name in null_names[:-1]}) == param ** 2 * cone

    cusp = dict.fromkeys(null_names, 0)
    cusp["V"] = 1
    assert null_norm.sub(**cusp) == 0
    for degree in (3, 4):
        form = null_right * weight ** (degree - 1) - null_left ** degree
        form -= sum(entry ** degree for entry in extra + [axial])
        check_singular(form, null_names, **cusp)
        section = form.sub(**dict.fromkeys(coordinates[2:] + ["z"], 0)).sub(V=1)
        assert section.sub(w=param ** degree, U=param ** (degree - 1)) == 0
        assert winding_cycles(degree, degree - 1) == [degree]
    local = flat.sub(alpha=0, w=param ** 2, z=param * lead)
    assert local == param ** 4 * (radial + lead ** 4 - param ** 4)
    local = cubic.sub(w=param ** 3, z=param * lead)
    assert local == param ** 3 * (lead ** 3 + 8 * radial + 8 * param ** 2 * lead ** 2 - 8 * param ** 6)
    crossing = flat.sub(alpha=0, z=weight * lead) - radial * weight ** 2
    assert crossing == weight ** 4 * (lead ** 4 - 1)
    residual = lead ** 3 + 8 * lead ** 2 - 8
    assert cubic.sub(z=weight * lead) - 8 * weight * radial == weight ** 3 * residual
    assert residual.derivative("lead") == lead * (3 * lead + 16)
    assert residual.sub(lead=0) != 0 and residual.sub(lead=Fraction(-16, 3)) != 0
    assert winding_cycles(3, 1) == [3]
    assert winding_cycles(3, 3) == [1, 1, 1]
    assert winding_cycles(4, 2) == [2, 2]
    assert winding_cycles(4, 4) == [1, 1, 1, 1]
    print(f"exact: d={dimension} quartic at infinity and null-coordinate discriminant; "
          "auxiliary: cone, other singular mirrors and prescribed cusp cycles OK")


def check_valuations():
    norm, axial, weight, lead, param, base = variables("q z w lead t s")
    quartic = (norm + weight ** 2) ** 2 + axial ** 2 * weight ** 2 - 2 * weight ** 4
    ordinary = quartic.sub(q=weight * lead - weight ** 2)
    doubled = quartic.sub(q=weight ** 2 * (lead - 1), z=0)
    assert ordinary == weight ** 2 * (lead ** 2 + axial ** 2 - 2 * weight ** 2)
    assert doubled == weight ** 4 * (lead ** 2 - 2)
    assert ordinary.order("w") == 2 and doubled.order("w") == 4
    vertical = axial ** 4 + base ** 2 - 1
    assert 2 * (1 - base ** 2) * vertical.derivative("s") - base * axial * vertical.derivative("z") == -4 * base * vertical
    assert vertical.sub(s=1 + param ** 4, z=param * lead) == param ** 4 * (2 + lead ** 4 + param ** 4)
    assert winding_cycles(4, 1) == [4]

    inner = Fraction(-1, 14)
    square = Fraction(-125, 343)
    assert Fraction(3, 5) * Fraction(-19, 42) + Fraction(1, 5) == inner
    tangent = quartic.sub(w=1, z=Fraction(1, 5) + param,
                          q=Fraction(2, 5) + 2 * inner * param + square * param ** 2)
    assert tangent == 4 * inner * square * param ** 3 + square ** 2 * param ** 4
    assert tangent.order("t") == 3 and square != 0
    tangent = Fraction(15, 16) - param * Fraction(1, 2) - Fraction(3, 2) * param ** 2
    tangent += (param + Fraction(1, 2)) ** 4 - 1
    assert tangent == 2 * param ** 3 + param ** 4
    assert tangent.order("t") == 3 and 1 - Fraction(3, 2) != 0
    print("exact: quartic orders and triple contact; auxiliary: D-finite ODE, "
          "prescribed 4-cycle and second contact OK")


def check_planar_flex():
    axial = variable("z")
    radial_square = 1 - axial ** 4
    flex_factor = axial ** 4 - 3
    numerator = -6 * axial ** 2 * radial_square - 4 * axial ** 6
    assert numerator == 2 * axial ** 2 * flex_factor
    assert numerator.derivative("z") == 12 * axial * flex_factor + 24 * axial
    metric = radial_square + 4 * axial ** 6
    remainder = metric - (4 * axial ** 2 - 1) * flex_factor
    assert remainder == 12 * axial ** 2 - 2
    assert remainder * (12 * axial ** 2 + 2) - 144 * flex_factor == 428
    print("auxiliary: plane x^2 + z^4 = 1, simple nonisotropic complex flex OK")


def check_curved_residues():
    """Extract the simple-pole coefficient from the cleared ambient determinant."""
    quarter, half, three_quarters = Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)
    unit = (Fraction(2, 3), Fraction(-2, 3), Fraction(1, 3))
    samples = [((half, half, half), unit),
               ((quarter, half, three_quarters), unit),
               ((half, half, three_quarters), unit),
               ((quarter, quarter, half, half), (half, -half, half, -half))]
    parameter = variable("t")
    for curvature in (-1, 1):
        count = repeated = 0
        for axes, speeds in samples:
            assert dot(speeds, speeds) == 1
            position = (0,) * len(axes) + (1,)
            velocity = speeds + (0,)
            metric = (1,) * len(axes) + (curvature,)
            spectrum = axes + (-curvature,)
            assert -curvature not in axes
            distinct = sorted(set(spectrum))
            denominator = math.prod(parameter + axis for axis in distinct)
            cofactors = [sign * math.prod(parameter + other for other in distinct if other != axis)
                         for sign, axis in zip(metric, spectrum)]

            def pairing(left, right):
                return sum(factor * first * second
                           for factor, first, second in zip(cofactors, left, right))

            numerator = (pairing(position, velocity) ** 2
                         - pairing(position, position) * pairing(velocity, velocity))
            for axis in sorted(set(axes)):
                assert denominator.sub(t=-axis) == numerator.sub(t=-axis) == 0
                slope = denominator.derivative("t").sub(t=-axis).terms[()]
                linear = numerator.derivative("t").sub(t=-axis).terms[()]
                residue = Fraction(linear, slope ** 2)
                speed_squared = sum(speed ** 2 for value, speed in zip(axes, speeds) if value == axis)
                assert speed_squared > 0
                assert residue == curvature * speed_squared / (axis + curvature)
                assert residue != curvature * speed_squared / (-axis - curvature)
                if axis == half and speed_squared == 1:
                    assert residue == (Fraction(2, 3) if curvature == 1 else 2)
                count += 1
                repeated += axes.count(axis) > 1
        assert (count, repeated) == (8, 4)
        print(f"exact: curvature {curvature:+d}, {count} determinant residues including "
              f"{repeated} repeated blocks; old sign rejected throughout")


def check_reflection():
    first, second, axial, factor, vertical, time = variables("x y z factor vertical time")
    velocity = variables("vx vy vz")
    normal = (factor * first, factor * second, vertical)
    square = dot(normal, normal)
    incidence = dot(normal, velocity)
    outgoing = [square * speed - 2 * incidence * component for speed, component in zip(velocity, normal)]
    angular = first * velocity[1] - second * velocity[0]
    assert first * outgoing[1] - second * outgoing[0] == square * angular
    assert (first + time * velocity[0]) * velocity[1] - (second + time * velocity[1]) * velocity[0] == angular
    assert dot(outgoing, outgoing) == square ** 2 * dot(velocity, velocity)
    assert dot(outgoing, normal) == -square * incidence

    param, mark, offset, slope, height, cubic = variables("t b A D M c")
    graph = cubic * first ** 3 + first * second + second ** 2 + first ** 2 * second + first ** 4
    contact = dict(x=param * mark, y=param ** 3 * (offset + mark * slope))
    graph_value = graph.sub(**contact)
    grad_first = graph.derivative("x").sub(**contact)
    grad_second = graph.derivative("y").sub(**contact)
    assert (graph_value - cubic * param ** 3 * mark ** 3).order("t") == 4
    assert (grad_first - 3 * cubic * param ** 2 * mark ** 2).order("t") >= 3
    assert grad_second.order("t") == 1
    assert graph.derivative("x").derivative("x").sub(**contact).coefficient("t", 1) == 6 * cubic * mark
    covector = [-grad_first, -grad_second, 1]
    direction = [1, param ** 2 * slope, param ** 2 * height]
    excess = dot(covector, direction)
    assert excess.coefficient("t", 2) == height - 3 * cubic * mark ** 2
    assert excess.order("t") == 2
    position = [contact["x"], contact["y"], graph_value]
    for curvature in (0, -1, 1):
        normal = [component + curvature * coord * dot(position, covector)
                  for component, coord in zip(covector, position)]
        divisor = dot(covector, normal)
        assert (divisor - 1).order("t") >= 2
        reflected = [speed * divisor - 2 * excess * component
                     for speed, component in zip(direction, normal)]
        assert (reflected[0] - divisor).order("t") >= 4
        assert (reflected[1] - param ** 2 * slope * reflected[0]).order("t") >= 3
        expected = 6 * cubic * mark ** 2 - height
        assert (reflected[2] - param ** 2 * expected * reflected[0]).order("t") >= 3
        intercept = graph_value * reflected[0] - param * mark * reflected[2]
        assert intercept.coefficient("t", 3) == cubic * mark ** 3 - mark * expected
    print("Reflection, angular momentum, speed, weighted graph and reflected slopes (curvatures 0,+1,-1) OK")


def check_cubic():
    previous, mark, following, argument, ratio, multiplier = variables("a b e s r w")
    incoming = previous ** 2 + previous * mark + mark ** 2
    intercept = -previous * mark * (previous + mark)
    assert argument ** 3 - incoming * argument - intercept == (argument - previous) * (argument - mark) * (argument + previous + mark)
    reflected = 6 * mark ** 2 - incoming
    equation = following ** 2 + mark * following + previous ** 2 + previous * mark - 4 * mark ** 2
    assert following ** 3 - mark ** 3 - (following - mark) * reflected == (following - mark) * equation
    slope = mark ** 2 + mark * following + following ** 2
    offset = -mark * following * (mark + following)
    assert slope - reflected == equation
    assert offset - (mark ** 3 - mark * reflected) == -mark * equation
    assert equation.sub(a=ratio * mark, e=multiplier * mark) == mark ** 2 * (ratio ** 2 + ratio + multiplier ** 2 + multiplier - 4)
    discriminant = 17 - 4 * ratio - 4 * ratio ** 2
    assert discriminant.derivative("r") ** 2 + 16 * discriminant == 288
    assert (2 * multiplier + 1) ** 2 - discriminant == 4 * (ratio ** 2 + ratio + multiplier ** 2 + multiplier - 4)
    assert equation.sub(a=1, b=1) == (following - 1) * (following + 2)
    assert discriminant.sub(r=1) == 9 and discriminant.sub(r=0) == 17
    assert winding_cycles(2, 1) == [2]
    print("exact: cubic secants, shared sibling line, divided recurrence, diagonal roots, "
          "simple discriminant zero and prescribed transposition OK")


def check_model_invariants(limit):
    slope = variable("slope")
    reflected = 6 - slope
    for weight in range(2, limit + 1):
        basis = {}
        for intercept_power in range(weight // 3 + 1):
            remaining = weight - 3 * intercept_power
            if remaining % 2:
                continue
            slope_power = remaining // 2
            incoming = slope ** slope_power * (1 - slope) ** intercept_power
            outgoing = reflected ** slope_power * (1 - reflected) ** intercept_power
            difference = incoming - outgoing
            while difference.terms:
                pivot = max(difference.terms, key=len)
                if pivot not in basis:
                    basis[pivot] = difference
                    break
                row = basis[pivot]
                difference = row.terms[pivot] * difference - difference.terms[pivot] * row
            else:
                raise AssertionError(f"Cubic invariant at weight {weight}")
    print(f"Exact full column ranks for scalar cubic invariant test, weights 2 through {limit} OK")


def check_hessian_identity(size):
    indices = range(size)
    hessian = [[variable(f"H{min(row, col)}{max(row, col)}") for col in indices] for row in indices]
    tensor = [[variable(f"B{min(row, col)}{max(row, col)}") for col in indices] for row in indices]
    trace = [variable(f"a{row}") for row in indices]

    def third(row, col, axis):
        return trace[axis] * hessian[row][col] + trace[row] * hessian[axis][col] + trace[col] * hessian[row][axis]

    def fourth(row, col, axis, last):
        result = 0
        for first, second, third_index in ((axis, row, col), (row, col, axis), (col, axis, row)):
            result += (tensor[first][last] + trace[first] * trace[last]) * hessian[second][third_index]
            result += trace[first] * third(second, third_index, last)
        return result

    for row, col, axis, last in itertools.product(indices, repeat=4):
        commutator = fourth(row, col, axis, last) - fourth(row, col, last, axis)
        expected = tensor[row][last] * hessian[col][axis] + tensor[col][last] * hessian[row][axis]
        expected -= tensor[row][axis] * hessian[col][last] + tensor[col][axis] * hessian[row][last]
        assert commutator == expected
    print(f"Hessian commutator in {size} tangent dimensions OK")


SCALE = 1 << 180


def ceiling(numerator, denominator):
    return -((-numerator) // denominator)


def reciprocal(interval):
    lower, upper = interval
    assert lower * upper > 0 and lower <= upper
    return SCALE ** 2 // upper, ceiling(SCALE ** 2, lower)


def multiply(left, right):
    products = [first * second for first in left for second in right]
    return min(products) // SCALE, ceiling(max(products), SCALE)


def add(*intervals):
    return tuple(map(sum, zip(*intervals)))


def negate(interval):
    return -interval[1], -interval[0]


def line_box(previous, mark):
    product = multiply(previous, mark)
    slope = add(multiply(previous, previous), product, multiply(mark, mark))
    intercept = negate(multiply(product, add(previous, mark)))
    return slope, intercept


def enclosing_box(first, second):
    result = []
    for left, right in zip(first, second):
        assert max(left[0], right[0]) <= min(left[1], right[1])
        result.append((min(left[0], right[0]), max(left[1], right[1])))
    return tuple(result)


def check_disjoint(boxes):
    active = []
    for slope, intercept in sorted(boxes):
        active = [box for box in active if box[0][1] >= slope[0]]
        for other_slope, other_intercept in active:
            assert other_intercept[1] < intercept[0] or intercept[1] < other_intercept[0]
        active.append((slope, intercept))


def discriminant_at(scaled):
    return 17 * SCALE ** 2 - 4 * scaled * SCALE - 4 * scaled ** 2


def roots_at(interval):
    lower, upper = interval
    assert -SCALE // 2 < lower <= upper and discriminant_at(upper) > 0
    low_root = math.isqrt(discriminant_at(upper))
    high_root = math.isqrt(discriminant_at(lower)) + 1
    positive = (low_root - SCALE) // 2, ceiling(high_root - SCALE, 2)
    negative = (-high_root - SCALE) // 2, ceiling(-low_root - SCALE, 2)
    return positive, negative


def check_tree(depth):
    center = (math.isqrt(18 * SCALE ** 2) - SCALE) // 2
    assert discriminant_at(center) > 0 > discriminant_at(center + 1)
    parent = (center, center + 1)
    for level in range(depth):
        inverse = reciprocal(parent)
        assert 0 < inverse[0] <= inverse[1] < SCALE
        prefix, unused = roots_at(inverse)
        assert SCALE < prefix[0] <= prefix[1] < center
        forward = reciprocal(roots_at(prefix)[0])
        assert forward[0] <= parent[1] and parent[0] <= forward[1]
        parent = prefix
    half = (SCALE // 2, SCALE // 2)
    full = (SCALE, SCALE)
    nodes = [(half, half, full)]
    for level in range(1, depth + 1):
        children = []
        lines = []
        for ratio, previous, mark in nodes:
            positive, negative = roots_at(ratio)
            assert positive[0] > SCALE and negative[1] < -2 * SCALE
            boxes = []
            for multiplier in (positive, negative):
                next_ratio = reciprocal(multiplier)
                following = multiply(mark, multiplier)
                assert -SCALE // 2 < next_ratio[0] <= next_ratio[1] < SCALE
                assert following[0] * following[1] > 0
                reconstructed = multiply(mark, reciprocal(following))
                assert reconstructed[0] <= next_ratio[1] and next_ratio[0] <= reconstructed[1]
                children.append((next_ratio, mark, following))
                boxes.append(line_box(mark, following))
            incoming, unused = line_box(previous, mark)
            slope = add(multiply((6 * SCALE, 6 * SCALE), multiply(mark, mark)), negate(incoming))
            intercept = multiply(mark, add(multiply(mark, mark), negate(slope)))
            lines.append(enclosing_box(enclosing_box(*boxes), (slope, intercept)))
        nodes = sorted(children)
        assert len(nodes) == 2 ** level
        for left, right in zip(nodes, nodes[1:]):
            assert left[0][1] < right[0][0]
        check_disjoint(lines)
        assert len(lines) == 2 ** (level - 1)
    print(f"intervals: scale 2^180, r=1/2, b=c=1, depths 1..{depth}, inverse prefixes; "
          f"final {len(nodes)} disjoint ratios, {len(lines)} disjoint (M,J) boxes "
          "after merging siblings by the cubic identity")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O: checks use assertions")
    print(f"Python {sys.version.split()[0]} on {sys.platform}; finite checks only, not proof premises")
    for dimension in (3, 4):
        check_closures(dimension)
        check_hessian_identity(dimension - 1)
    check_valuations()
    check_planar_flex()
    check_reflection()
    check_curved_residues()
    check_cubic()
    check_model_invariants(30)
    check_tree(12)
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        memory *= 1024
    assert memory < 256_000_000
    print(f"PASS; OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']}; peak RSS {memory} bytes")


if __name__ == "__main__":
    main()
