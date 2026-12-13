"""Independent, deliberately small scalar oracle. Python standard library only."""
import math

# wave numbers, spatial signs and temporal signs from PDF table 1.
MODES = {1: (1, 1, 1), 2: (1, 1, 2), 3: (1, 2, 3),
         4: (3, 2, 2), 5: (2, 1, 1), 6: (2, 1, 2),
         7: (2, 2, 1), 8: (2, 4, 6)}
PERIODIC = {v: tuple(m % 2 == 0 for m in modes) for v, modes in MODES.items()}


def initial(v, n, i, j, k):
    # Variants 6 and 7 have two minus signs that cancel identically.
    return math.prod(math.sin(math.pi * m * q / n)
                     for m, q in zip(MODES[v], (i, j, k)))


def exact(v, n, lengths, t, i, j, k):
    omega = math.pi * math.sqrt(sum((m / l) ** 2 for m, l in zip(MODES[v], lengths)))
    return initial(v, n, i, j, k) * math.cos(omega * t)


def solve(v, n, lengths, dt, steps):
    if v not in MODES or type(n) is not int or n < 2 or type(steps) is not int or steps < 0:
        raise ValueError('invalid grid, variant or steps')
    if len(lengths) != 3 or any(not math.isfinite(l) or l <= 0 for l in lengths):
        raise ValueError('invalid lengths')
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('invalid dt')
    weights = [(dt * n / l) ** 2 for l in lengths]
    if sum(weights) > 1:
        raise ValueError('CFL exceeded')
    size = n + 1
    def idx(i, j, k):
        return (i * size + j) * size + k
    nodes = [(i, j, k) for i in range(size) for j in range(size) for k in range(size)]
    periodic = PERIODIC[v]
    def fixed(q):
        return any(not p and x in (0, n) for p, x in zip(periodic, q))
    def canonical(q):
        return tuple(x % n if p else x for p, x in zip(periodic, q))
    old = [0.0 if fixed(q) else initial(v, n, *canonical(q)) for q in nodes]
    layers = [old]
    for step in range(1, steps + 1):
        current = layers[-1]
        new = [0.0] * len(old)
        for q in nodes:
            if fixed(q):
                continue
            q = canonical(q)
            c = current[idx(*q)]
            lap = 0.0
            for axis, weight in enumerate(weights):
                a, b = list(q), list(q)
                a[axis] -= 1
                b[axis] += 1
                if periodic[axis]:
                    a[axis] %= n
                    b[axis] %= n
                lap += weight * (current[idx(*a)] - 2*c + current[idx(*b)])
            value = c + lap/2 if step == 1 else 2*c - layers[-2][idx(*q)] + lap
            # Copy canonical result also to the duplicated periodic endpoints.
            new[idx(*q)] = value
        for q in nodes:
            if not fixed(q):
                new[idx(*q)] = new[idx(*canonical(q))]
        layers.append(new)
    return layers


def errors(field, v, n, lengths, t):
    size = n + 1
    return max(abs(field[(i*size+j)*size+k] - exact(v, n, lengths, t, i, j, k))
               for i in range(size) for j in range(size) for k in range(size))


def metrics(field, v, n, lengths, t):
    """MAX, MAE and RMSE over all (N+1)^3 nodes, including boundary copies."""
    size = n + 1
    factors = [[math.sin(math.pi * mode * q / n) for q in range(size)]
               for mode in MODES[v]]
    omega = math.pi * math.sqrt(sum((m / l) ** 2 for m, l in zip(MODES[v], lengths)))
    temporal = math.cos(omega * t)
    diffs = [abs(field[(i*size+j)*size+k] - factors[0][i]*factors[1][j]*factors[2][k]*temporal)
             for i in range(size) for j in range(size) for k in range(size)]
    return dict(max_error=max(diffs), mae=math.fsum(diffs)/len(diffs),
                rmse=math.sqrt(math.fsum(d*d for d in diffs)/len(diffs)))
