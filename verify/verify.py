"""Finite checks only, not proof premises. Run with unoptimized CPython 3.8+
on macOS or Linux (stdlib resource: peak RSS in bytes or KiB, respectively).
All fixtures are deterministic. Modular ranks witness only the sampled matrices;
the interval computation assumes the cubic recurrence. The last two tests use
binary64 floats, not certified enclosures.
"""

import math
import resource
import sys
from collections import Counter
from fractions import Fraction


PRIME = 65537


class Poly(dict):
    def __init__(self, value=0):
        if isinstance(value, str):
            super().__init__({(value,): 1})
        elif isinstance(value, dict):
            super().__init__((key, coeff) for key, coeff in value.items() if coeff)
        else:
            super().__init__({(): value} if value else {})

    def __add__(self, other):
        result = Counter(self)
        result.update(Poly(other))
        return Poly(result)

    __radd__ = __add__

    def __neg__(self):
        return Poly({key: -coeff for key, coeff in self.items()})

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        result = Counter()
        other = Poly(other)
        for left, first in self.items():
            for right, second in other.items():
                result[tuple(sorted(left + right))] += first * second
        return Poly(result)

    __rmul__ = __mul__

    def __pow__(self, power):
        result = Poly(1)
        for index in range(power):
            result *= self
        return result

    def diff(self, name):
        result = Counter()
        for term, coeff in self.items():
            if name in term:
                index = term.index(name)
                result[term[:index] + term[index+1:]] += coeff * term.count(name)
        return Poly(result)

    def order(self, name):
        return min((term.count(name) for term in self), default=10**6)


def symbols(names):
    return tuple(Poly(name) for name in names.split())


def dot(first, second):
    assert len(first) == len(second)
    return sum(left * right for left, right in zip(first, second))


def quartic(dimension):
    names = ['coord%d' % index for index in range(dimension)]
    coords = list(map(Poly, names))
    height = Poly('height')
    speed = [Poly('speed%d' % index) for index in range(dimension)]
    radius = dot(coords, coords)
    equation = (radius + height**2)**2 + coords[-1]**2 * height**2 - 2 * height**4
    assert (equation - radius**2).order('height') >= 2
    normal = [equation.diff(name) for name in names]
    assert equation.diff('height').order('height') >= 1
    for entry, coord in zip(normal, coords):
        assert (entry - 4 * coord * radius).order('height') >= 2
    for left in range(dimension - 1):
        for right in range(left):
            momentum = coords[left] * speed[right] - coords[right] * speed[left]
            assert not (coords[left] * normal[right] - coords[right] * normal[left])
            assert not dot([momentum.diff(name) for name in names], speed)


def commutator(size):
    linear = [Poly('a%d' % row) for row in range(size)]

    def hess(row, col):
        return Poly('h%d%d' % (min(row, col), max(row, col)))

    def deriv(row, col):
        return Poly('p%d%d' % (min(row, col), max(row, col)))

    def third(row, col, axis):
        return (linear[row] * hess(col, axis) + linear[col] * hess(row, axis)
                + linear[axis] * hess(row, col))

    def fourth(row, col, axis, last):
        return sum(deriv(first, last) * hess(second, third_axis)
                   + linear[first] * third(second, third_axis, last)
                   for first, second, third_axis in
                   ((row, col, axis), (col, axis, row), (axis, row, col)))

    def residual(row, col, axis, last):
        return (deriv(row, last) - linear[row] * linear[last]) * hess(col, axis)

    for row in range(size):
        for col in range(size):
            for axis in range(size):
                for last in range(size):
                    first = fourth(row, col, axis, last) - fourth(row, col, last, axis)
                    second = (residual(row, col, axis, last) + residual(col, row, axis, last)
                              - residual(row, col, last, axis) - residual(col, row, last, axis))
                    assert first == second


def reflection_scaling():
    scale, mark, cubic, slope, transverse, offset, mixed, trace = symbols('t b c M D A f g')
    along = scale * mark
    side = scale**3 * (offset + mark * transverse)
    graph = cubic * along**3 + mixed * along * side + trace * side**2 + along**4
    normal = [-3*cubic*along**2 - mixed*side - 4*along**3,
              -mixed*along - 2*trace*side, Poly(1)]
    velocity = [Poly(1), scale**2 * transverse, scale**2 * slope]
    residual = dot(velocity, normal)
    assert (graph - scale**3*cubic*mark**3).order('t') >= 4
    assert (residual - scale**2*(slope-3*cubic*mark**2)).order('t') >= 3
    for curvature in (-1, 0, 1):
        position = [along, side, graph]
        projection = dot(position, normal)
        raised = [entry + curvature*coord*projection for entry, coord in zip(normal, position)]
        divisor = dot(normal, raised)
        assert (divisor - 1).order('t') >= 2
        first = divisor - 2*residual*raised[0]
        assert (first - divisor).order('t') >= 4
        assert (divisor*velocity[1] - 2*residual*raised[1] - first*velocity[1]).order('t') >= 3
        after = divisor*velocity[2] - 2*residual*raised[2]
        assert (after - first*scale**2*(6*cubic*mark**2-slope)).order('t') >= 3


def rank_mod(rows, prime):
    pivots = {}
    for row in rows:
        row = [value % prime for value in row]
        for col, value in enumerate(row):
            if not value:
                continue
            if col not in pivots:
                inverse = pow(value, prime-2, prime)
                pivots[col] = [(entry*inverse) % prime for entry in row]
                break
            for index in range(col, len(row)):
                row[index] = (row[index] - pivots[col][index]*value) % prime
    return len(pivots)


def cubic_tests():
    prime = PRIME
    for weight in range(2, 61):
        powers = [(left, (weight-2*left)//3) for left in range(weight//2+1)
                  if (weight-2*left) % 3 == 0]
        rows = [[slope**left*(1-slope)**right - (6-slope)**left*(slope-5)**right
                 for left, right in powers] for slope in range(weight+1)]
        assert rank_mod(rows, prime) == len(powers)
    roots = {value*value % prime: value for value in range(prime//2+1)}
    inverse_two = (prime+1)//2
    seed = (11, 1)
    layers = 25
    points = set()
    queue = [seed]
    for depth in range(layers):
        layer = []
        for previous, mark in queue:
            discr = (17*mark**2-4*previous*mark-4*previous**2) % prime
            if not discr or discr not in roots:
                continue
            for sign in (-1, 1):
                after = ((-mark+sign*roots[discr])*inverse_two) % prime
                if not after or after == mark or (after+2*mark) % prime == 0:
                    continue
                layer.append((mark, after))
                points.add(((mark**2+mark*after+after**2) % prime,
                            (-mark*after*(mark+after)) % prime))
        queue = layer
    assert len(points) == 149
    powers = [(left, right) for left in range(13) for right in range(13-left)]
    rows = [[slope**left*offset**right for left, right in powers]
            for slope, offset in sorted(points)[:110]]
    assert len(rows) == 110 and rank_mod(rows, prime) == len(powers) == 91
    print(f'modular: p={prime}, scalar weights 2..60 (weight 1 empty); seed={seed}, c=1, '
          f'{layers} layers, {len(points)} retained (M,J), first {len(rows)} sorted rows, '
          f'degree <=12, rank {len(powers)}')


UNIT = 10**55


def multiply(first, second):
    endpoints = [left*right for left in first for right in second]
    return min(endpoints)//UNIT, -((-max(endpoints))//UNIT)


def reciprocal(interval):
    lower, upper = interval
    assert lower*upper > 0
    return UNIT**2//upper, -((-UNIT**2)//lower)


def disjoint(intervals):
    count = 0
    last = None
    for lower, upper in sorted(intervals, key=lambda pair: pair[1]):
        assert lower <= upper
        if last is None or lower > last:
            count += 1
            last = upper
    return count


def model_tree(depth):
    def root_floor(value):
        return math.isqrt(17*UNIT**2 - 4*value*UNIT - 4*value**2)

    queue = [((UNIT//2, UNIT//2), (UNIT, UNIT))]
    for level in range(depth):
        layer = []
        for (lower, upper), mark in queue:
            assert -UNIT//2 < lower <= upper < UNIT
            bottom, top = root_floor(upper), root_floor(lower)+1
            for small, large in [(bottom, top), (-top, -bottom)]:
                step = ((small-UNIT)//2, -((UNIT-large)//2))
                layer.append((reciprocal(step), multiply(mark, step)))
        queue = layer
    ratios, lines = [], []
    for ratio, mark in queue:
        ratios.append(ratio)
        pair = multiply(ratio, (ratio[0]+UNIT, ratio[1]+UNIT))
        square = multiply(mark, mark)
        slope = multiply(square, (pair[0]+UNIT, pair[1]+UNIT))
        negative_offset = multiply(multiply(square, mark), pair)
        lines.append((slope[0]-negative_offset[1], slope[1]-negative_offset[0]))
    ratio_count, projection_count = disjoint(ratios), disjoint(lines)
    assert ratio_count == 2**depth
    assert projection_count == 2**(depth-1)
    print(f'intervals: scale 10^55, r=1/2, b=c=1, depth {depth}: {ratio_count} disjoint '
          f'ratios, {projection_count} disjoint M+J projections (line lower bound)')


def normal_eigenvalue_tests():
    shapes = ((1, 1, 1), (1, 1, 3), (1, 2, 3), (2, 2, 3, 3))
    count = limits = 0
    for radii in shapes:
        unit = ((Fraction(2, 3), Fraction(-2, 3), Fraction(1, 3)) if len(radii) == 3
                else (Fraction(1, 2),) * 4)
        for direction in ((1,) + (0,) * (len(radii)-1), unit):
            hit = [radius*coord for radius, coord in zip(radii, direction)]
            for shift in (Fraction(-1), Fraction(0), Fraction(1, 2)):
                shape = [radius**2-shift for radius in radii]
                normal = [coord/(axis+shift) for coord, axis in zip(hit, shape)]
                assert dot(hit, normal) == 1
                for level in (shift-Fraction(1, 2), shift, shift+1, shift+5):
                    inverse = [1/(axis+level) for axis in shape]
                    raised = [entry*coord for entry, coord in zip(inverse, hit)]
                    quadratic = dot(hit, raised)
                    matrix = [[left*right + ((1-quadratic)*inverse[row] if row == col else 0)
                               for col, right in enumerate(raised)]
                              for row, left in enumerate(raised)]
                    image = [dot(row, normal) for row in matrix]
                    if level == shift:
                        eigenvalue = dot(normal, normal)
                        old_value = -dot(normal, normal)
                        limits += 1
                    else:
                        eigenvalue = (quadratic-1)/(shift-level)
                        old_value = (1-quadratic)/(shift-level)
                    assert image == [eigenvalue*entry for entry in normal]
                    assert image != [old_value*entry for entry in normal]
                    count += 1
    assert (count, limits) == (96, 24)
    print(f'exact: M_t U_q x, {count} rational cases including {limits} at t=q; '
          'old sign rejected throughout')


def pencil_tests():
    first, second, third, other, cross, last = symbols('a b c A B C')
    numerator = ((second*(1-other)-cross*(1-first))*(third-last)
                 + (second*last-cross*third)*(first-other)
                 + ((1-first)*last-(1-other)*third)*(second-cross))
    assert not numerator
    for dimension in (3, 4, 7, 11):
        shape = [Fraction(index*index) for index in range(dimension)]
        for shift in (1, 5):
            shapes = [entry+shift for entry in shape]
            normal = [Fraction(2*index-3, index+1) for index in range(dimension)]
            scaled = [entry*coord for entry, coord in zip(shapes, normal)]
            denominator = dot(normal, scaled)
            line = [Fraction(index+1, 2*index+3) for index in range(dimension)]
            reflected = [coord-2*dot(line, normal)/dot(normal, normal)*axis
                         for coord, axis in zip(line, normal)]

            def dual_cone(covector):
                return dot(scaled, covector)**2/denominator - sum(
                    entry*coord**2 for entry, coord in zip(shape, covector))

            def discriminant(vector, level):
                inverse = [1/(entry+level) for entry in shape]
                raised = [entry*coord for entry, coord in zip(inverse, scaled)]
                return (dot(vector, raised)**2/denominator + (1-dot(scaled, raised)/denominator)
                        * sum(entry*coord**2 for entry, coord in zip(inverse, vector)))

            assert dual_cone(line) == dual_cone(reflected)
            for level in (1, 2, 5, 7):
                assert discriminant(line, level) == discriminant(reflected, level)
    horizontal, side = symbols('y1 y2')
    transverse = 3
    axial = Fraction(4)
    displacement_squared = (transverse-1)*(axial-transverse)/(transverse*axial)
    assert displacement_squared == Fraction(1, 6)
    assert axial*(1-transverse) == transverse*(1-transverse-axial*displacement_squared)
    assert not (axial*horizontal**2 + transverse*side**2 + axial*displacement_squared-1
                - transverse*(horizontal**2+side**2-1) - (axial-transverse)*horizontal**2
                - axial**2*displacement_squared/(axial-transverse))


def momentum_tests():
    for dimension in (3, 4, 6, 9):
        position = [index**2+2 for index in range(dimension)]
        velocity = [3*index-1 for index in range(dimension)]
        skew = [[position[row]*velocity[col]-velocity[row]*position[col]
                 for col in range(dimension)] for row in range(dimension)]
        norm = sum(dot(row, row) for row in skew)//2
        numerator = [[dot(first, second) for second in skew] for first in skew]
        assert sum(row[index] for index, row in enumerate(numerator)) == 2*norm
        for vector in (position, velocity):
            assert [dot(row, vector) for row in numerator] == [norm*entry for entry in vector]
        generators, chain = [], []
        for row in range(1, dimension):
            gradient = [0]*(2*dimension) if not chain else chain[-1][:]
            for col in range(row):
                generator = [0]*(2*dimension)
                generator[row], generator[col] = velocity[col], -velocity[row]
                generator[row+dimension], generator[col+dimension] = -position[col], position[row]
                generators.append(generator)
                gradient = [entry + 2*skew[row][col]*derivative
                            for entry, derivative in zip(gradient, generator)]
            chain.append(gradient)

        def brackets(vectors):
            return [[dot(first[:dimension], second[dimension:])
                     - dot(first[dimension:], second[:dimension]) for first in vectors]
                    for second in vectors]

        assert rank_mod(generators, PRIME) == 2*dimension-3
        assert rank_mod(brackets(generators), PRIME) == 2*dimension-4
        assert rank_mod(chain, PRIME) == dimension-1
        assert not any(any(row) for row in brackets(chain))
    print('exact: integer momentum and chain bracket samples')
    print(f'modular: p={PRIME}, momentum, bracket and chain rank witnesses, k=3,4,6,9')


def metric_tests():
    for sign in (-1, 1):
        point = [Fraction(1, 5), Fraction(-2, 9), Fraction(3, 11)]
        conormal = [Fraction(3, 7), Fraction(7, 8), Fraction(5, 6)]
        velocity = [Fraction(5, 4), Fraction(2, 3), Fraction(-1, 6)]
        sigma = 1+sign*dot(point, point)

        def lower(vector):
            return [entry/sigma - sign*base*dot(point, vector)/sigma**2
                    for entry, base in zip(vector, point)]

        raised = [sigma*(entry+sign*base*dot(point, conormal))
                  for entry, base in zip(conormal, point)]
        assert lower(raised) == conormal
        scale = 2*dot(conormal, velocity)/dot(conormal, raised)
        reflected = [entry-scale*axis for entry, axis in zip(velocity, raised)]
        assert dot(reflected, lower(reflected)) == dot(velocity, lower(velocity))
        assert dot(conormal, reflected) == -dot(conormal, velocity)
        length_squared = sigma**2*dot(velocity, lower(velocity))
        for vector in (velocity, reflected):
            along = [base+entry/7 for base, entry in zip(point, vector)]
            factor = 1+sign*dot(along, along)
            assert factor > 0
            assert factor*dot(vector, vector)-sign*dot(along, vector)**2 == length_squared


def shell_orbit():
    shape = [0., 1., 2., 3., 5.]
    position = [2., 0., 0., 0., 0.]
    direction = [-1., 0.12, -0.06, 0.1, 0.03]
    length = math.sqrt(dot(direction, direction))
    direction = [coord/length for coord in direction]

    def data(parameter):
        raised = [coord/(axis+parameter) for axis, coord in zip(shape, position)]
        speed = sum(coord**2/(axis+parameter) for axis, coord in zip(shape, direction))
        mixed = dot(raised, direction)
        return speed, mixed, mixed**2+(1-dot(raised, position))*speed

    levels = (1., 1.5, 2., 4., 9.)
    initial = [data(level)[2] for level in levels]
    maximum = 0.
    for index in range(1000):
        level = 1. if index % 2 == 0 else 4.
        speed, mixed, discr = data(level)
        sign = -1 if level == 1. else 1
        duration = (-mixed+sign*math.sqrt(discr))/speed
        assert duration > 0
        position = [base+duration*coord for base, coord in zip(position, direction)]
        normal = [coord/(axis+level) for coord, axis in zip(position, shape)]
        assert abs(dot(position, normal)-1) < 2e-14
        factor = 2*dot(direction, normal)/dot(normal, normal)
        direction = [coord-factor*axis for coord, axis in zip(direction, normal)]
        maximum = max(maximum, max(abs(data(param)[2]-expected)
                                   for param, expected in zip(levels, initial)))
    assert maximum < 1e-10
    print('float: 5D shell, 1000 prescribed alternating hits (1,4), hit error <2e-14; '
          'max drift in five sampled pencil values %.3g <1e-10' % maximum)


def waist_test():
    radius = math.sqrt(math.sqrt(2)-1)
    curvature = (1+1/(2*math.sqrt(2)))/radius
    momentum = radius*0.83
    length = math.sqrt(radius**2-momentum**2)

    def reflected(height, speed):
        horizontal = math.sqrt(1-speed**2)
        offset = momentum/horizontal
        lower, upper = 0., 2*radius
        for iteration in range(65):
            flight = (lower+upper)/2
            point = [flight*horizontal, -offset, height+flight*speed]
            size = 1+dot(point, point)
            if size**2 + point[-1]**2 > 2:
                upper = flight
            else:
                lower = flight
        normal = [4*size*coord for coord in point]
        normal[-1] += 2*point[-1]
        incoming = [horizontal, 0., speed]
        after = [entry-2*dot(incoming, normal)*axis/dot(normal, normal)
                 for entry, axis in zip(incoming, normal)]
        assert abs(point[0]*after[1]-point[1]*after[0]-momentum) < 1e-13
        duration = -dot(point[:2], after[:2])/dot(after[:2], after[:2])
        return point[-1]+duration*after[-1], after[-1]

    step = 1e-6
    height_col = [value/step for value in reflected(step, 0.)]
    speed_col = [value/step for value in reflected(0., step)]
    trace = height_col[0]+speed_col[1]
    det = height_col[0]*speed_col[1]-height_col[1]*speed_col[0]
    assert abs(trace-(2-4*length**2*curvature/radius)) < 1e-9
    assert abs(det-1) < 1e-9
    print('float: quartic waist, ell/R=0.83, 65 bisections, one-sided step 1e-6, '
          'momentum error <1e-13; trace %.12f, determinant %.12f (tol 1e-9)' % (trace, det))


def run():
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    print(f'Python {sys.version.split()[0]} on {sys.platform}; finite checks only, not proof premises')
    for dimension in (3, 4, 6):
        quartic(dimension)
    commutator(3)
    reflection_scaling()
    pencil_tests()
    metric_tests()
    print('exact: quartics d=3,4,6; Hessian size 3; scaled graph (0,+1,-1); '
          'pencils d=3,4,7,11; chart lengths (+1,-1)')
    normal_eigenvalue_tests()
    momentum_tests()
    cubic_tests()
    model_tree(12)
    shell_orbit()
    waist_test()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        rss *= 1024
    assert rss < 300000000
    print('PASS; peak RSS %d bytes' % rss)


if __name__ == '__main__':
    run()
