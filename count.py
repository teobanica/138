"""Numbers of bonds, triangles and squares per site of the fcc lattice,
sorted by the numbers of first and second neighbor edges, and the resulting
exact coefficients of kappa_2, kappa_3, kappa_4 for the exchange part."""
from fractions import Fraction as Fr
from itertools import product
from collections import Counter
V = [v for v in product(range(-2, 3), repeat=3) if sum(x*x for x in v) in (2, 4) and sum(v) % 2 == 0]
typ = lambda v: {2: 1, 4: 2}.get(sum(x*x for x in v), 0)      # 1, 2: first, second neighbors
sub = lambda v, w: tuple(x-y for x, y in zip(v, w))
bonds = Counter(typ(v) for v in V)
print("neighbors", dict(bonds))
tri = Counter(); sq = Counter(); dbl = Counter()
for v in V:
    for w in V:
        t = typ(sub(w, v))
        if t: tri[tuple(sorted((typ(v), typ(w), t)))] += Fr(1, 6)
for v in V:
    for w in V:
        if w == v: continue
        for s in V:                                          # square 0, v, v+s, w
            c = tuple(x+y for x, y in zip(v, s))
            if c == (0, 0, 0) or c == w: continue
            t = typ(sub(w, c))
            if t: sq[tuple(sorted((typ(v), s and typ(s), t, typ(w))))] += Fr(1, 8)
print("triangles per site", {k: str(v) for k, v in sorted(tri.items())})
print("squares per site  ", {k: str(v) for k, v in sorted(sq.items())})
mono = lambda e: (e.count(1), e.count(2))
k2, k3, k4 = Counter(), Counter(), Counter()
for t, n in bonds.items():
    k2[mono((t, t))] += Fr(n, 2)*3; k3[mono((t,)*3)] += Fr(n, 2)*(-6); k4[mono((t,)*4)] += Fr(n, 2)*(-6)
for t, n in bonds.items(): k4[mono((t,)*4)] += Fr(n*(n-1), 2)*(-24)
k4[(2, 2)] += bonds[1]*bonds[2]*(-24)
for e, n in tri.items():
    k3[mono(e)] += 18*n
    for i in range(3): k4[mono(e+(e[i],))] += -24*n
for e, n in sq.items(): k4[mono(e)] += 72*n
for d, k in ((2, k2), (3, k3), (4, k4)):
    print("kappa_%d:" % d, " + ".join("(%s) J1^%d J2^%d" % (c/4**d, *m) for m, c in sorted(k.items(), reverse=True) if c))
