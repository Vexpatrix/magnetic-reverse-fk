"""Arb enclosures using direct 1F1 and rational bisection, without project inputs."""

from fractions import Fraction

from flint import arb, ctx


ctx.dps = 75


def scalar(value):
    value = Fraction(value)
    return arb(value.numerator) / value.denominator


def ball(a, b):
    return scalar(a).union(scalar(b))


def dtn(field, m, energy):
    p = abs(m)
    a = (1 + p - m - energy / field) / 2
    b = p + 1
    z = field / 2
    return p-z + field*a/b * z.hypgeom_1f1(a+1, b+1)/z.hypgeom_1f1(a, b)


def isolate(function, left, right):
    left, right = Fraction(left), Fraction(right)
    assert function(scalar(left)) > 0 and function(scalar(right)) < 0
    for _ in range(110):
        middle = (left + right)/2
        value = function(scalar(middle))
        if value > 0:
            left = middle
        elif value < 0:
            right = middle
        else:
            raise ArithmeticError('Indeterminate bisection sign')
    return ball(left, right)


def s2(field, m, energy):
    x = field/2-m
    return x*(field/2+m) - sum((x*x-sign*2*x-energy)**2
                               /(2*dtn(field, m+sign*2, energy))
                               for sign in (-1, 1))


def density(field, m, energy):
    # On u=r², expand two copies of M(a,b,zu) and exp(-zu). Every
    # omitted series is uniformly enclosed by an absolute geometric tail.
    z = field/2
    b = m+1
    a = (1-energy/field)/2
    order = 40
    assert 0 < a < 1 and 0 < z < 3
    M = [arb(1)]
    E = [arb(1)]
    for j in range(1, order+1):
        M.append(M[-1]*(a+j-1)*z/((b+j-1)*j))
        E.append(-E[-1]*z/j)
    tail_M = abs(M[-1])*z/(order+1)/(1-z/(order+2))
    tail_E = abs(E[-1])*z/(order+1)/(1-z/(order+2))
    assert tail_M < 1 and tail_E < 1

    def multiply(left, right):
        product = [arb(0) for _ in range(len(left)+len(right)-1)]
        for j, u in enumerate(left):
            for k, v in enumerate(right):
                product[j+k] += u*v
        return product

    integrand = multiply(multiply(M, M), E)
    integral = sum(value/(m+j+1) for j, value in enumerate(integrand))
    # Both full and truncated M and exp(-zu) have absolute bound exp(3)<21.
    error = 21**2*(2*tail_M+tail_E)
    integral += (-error).union(error)
    return 2*(-z).exp()*z.hypgeom_1f1(a,b)**2/integral


def main():
    # Existence by endpoint signs and continuity, identification by the
    # unique adjacent crossing and Saint-James relation of Helffer–Léna.
    for m in range(26):
        def crossing_equation(v):
            return dtn(2*(m+v), m, v*(v-1))

        right = Fraction(1)
        while crossing_equation(scalar(right)) > 0:
            right += Fraction(1, 8)
            assert right*(right-1) < 2*(m+right)
        x = isolate(crossing_equation, 1, right)
        field, energy = 2*(m+x), x*(x-1)
        assert dtn(field, m+1, energy).contains(0)
        left, right = s2(field,m,energy), s2(field,m+1,energy)
        assert left < 0 and right < 0
        print(f'm={m:2d}: B={field.str(14)}  lambda={energy.str(14)}  '
              f'S2-={left.str(13)}  S2+={right.str(13)}')
        if m == 0:
            hleft, hright = left*density(field,m,energy)/4, right*density(field,m+1,energy)/4
            print(f'  ratios: S2={(left/right).str(18)}, physical={(hleft/hright).str(18)}')
            print(f'  physical: left={hleft.str(18)}, right={hright.str(18)}')
            first_left = left

    values = []
    for point in ('4.0614747', '4.0615747', '4.0616747'):
        field = scalar(point)
        energy = isolate(lambda e: dtn(field, 1, e), 0, point)
        value = s2(field,1,energy)
        values.append(value)
        print(f'B={point}: S2={value.str(21)}')
    assert values[0] < values[1] > values[2]
    print(f'S2 ratio at bracket sample: {(first_left/values[1]).str(18)}')


if __name__ == '__main__':
    main()
