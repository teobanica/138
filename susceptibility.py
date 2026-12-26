"""Silver: the inverse susceptibility up to order 3, at both signs of T,
and the comparison with the Curie-Weiss laws measured in Helsinki."""
import numpy as np, itertools
from math import factorial, pi
from thermometer import kappas, nK, Dhz
tr = np.trace; det = np.linalg.det
def bond2(a): return 3*tr(a@a)+tr(a)**2/3
def bond3(a): return 10*det(a)+5/3*tr(a)*tr(a@a)-tr(a)**3/3
def triangle(a, b, c): return -10*tr(a@b@c)
def inverse(A, N):
    """Orders 1,2,3 in 1/T of the inverse of the 3N x 3N susceptibility matrix,
    by traces of 2^N x 2^N matrices, then summed over the sites, and traced."""
    s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.+0j, -1])]
    M = [np.kron(np.kron(np.eye(2**i), m), np.eye(2**(N-1-i))) for i in range(N) for m in s]
    H = sum(A[i, j][a, b]*M[3*i+a]@M[3*j+b] for i in range(N) for j in range(i) for a in range(3) for b in range(3))
    P = [np.eye(2**N, dtype=complex)]
    for _ in range(3): P.append(P[-1]@H)
    W = []
    for n in range(4):
        L = [sum(P[p]@x@P[n-p] for p in range(n+1)) for x in M]
        W.append((-1)**n/factorial(n+1)/2**N*np.array([[np.sum(l*y.T).real for y in M] for l in L]))
    z = [(-1)**n/factorial(n)*tr(P[n]).real/2**N for n in range(4)]
    X = []; Y = [np.eye(3*N)]
    for n in range(4): X.append(W[n]-sum(z[k]*X[n-k] for k in range(1, n+1)))
    for n in range(1, 4): Y.append(-sum(X[k]@Y[n-k] for k in range(1, n+1)))
    return [tr(y.reshape(N, 3, N, 3).sum((0, 2))) for y in Y[1:]]
def coefficients(j1, j2, d):
    """T/X = T + t + B/T + C/T^2 for a ball, X normalized to 1 for free spins."""
    k = kappas(j1, j2, d)
    return (3*j1+1.5*j2, k[0]+3/8*j1**2+3/16*j2**2,
            -5/9*k[1]+3/16*j1**3+3/32*j2**3+15/2*j1*d**2+15/32*j2*d**2)
def theta(T, c): return c[0]+c[1]/T+c[2]/T**2                  # 4 pi D/chi - T, T of any sign
# first neighbor exchange, orders 1 to 14 for X, from Kuz'min, and the inverse series
a14 = [12, 240, 6624, 234720, 10208832, 526810176, 31434585600, 2127785025024, 161064469168128, 13483480670745600,
       1237073710591635456, 123437675536945410048, 13308034251238570770432, 1541580126710320881573888]
a = [1.]+[v/4.**n/factorial(n) for n, v in enumerate(a14, 1)]
b = [1.]
for n in range(1, 15): b.append(-sum(a[k]*b[n-k] for k in range(1, n+1)))
b = [(-1)**n*x for n, x in enumerate(b)]                       # in powers of J1/T
def pade(c, m, x):
    n = len(c)-1-m; C = lambda i: c[i] if i >= 0 else 0.
    q = np.r_[1, np.linalg.solve([[C(n+i-j) for j in range(1, m+1)] for i in range(1, m+1)], [-C(n+i) for i in range(1, m+1)])]
    p = [sum(q[j]*C(i-j) for j in range(min(i, m)+1)) for i in range(n+1)]
    return np.polyval(p[::-1], x)/np.polyval(q[::-1], x)
def theta_resummed(T, j1, j2, d, m=6):
    c = coefficients(j1, j2, d); e = coefficients(j1, 0, 0)
    return T*pade(b, m, j1/T)-T+theta(T, [x-y for x, y in zip(c, e)])
# the points measured by Hakonen, Yin and Lounasmaa on thin foils, read by eye from their 2 figures: |T| in nK, 1/|chi|, 1-S/ln 2
plus = [(.8, 2.6, .39), (1.3, 2.9, .29), (2.0, 3.1, .19), (2.6, 3.6, .125), (3.0, 3.9, .087), (5.0, 4.4, .065),
        (6.5, 5.1, .050), (7.0, 6.6, .028), (10.2, 8.0, .015), (16.7, 10.7, .0077)]
minus = [(4.3, 1.3, .085), (6.5, 1.6, .058), (7.8, 3.0, .023), (8.2, 2.2, .037), (10.1, 4.1, .013), (16.6, 6.1, .0058)]
foil = -1/3                                                    # to be added to 1/chi, when passing from a ball to a foil
def average(e):
    """theta for a ball, averaged over the temperatures of the measured points above 1.9 nK"""
    j = (26.5*nK, -4*nK, Dhz*nK); c = coefficients(*j)
    return np.mean([theta_resummed(t, *j) if e > 0 and t < 4 else theta(e*t, c) for t, _, _ in (plus if e > 0 else minus) if t > 1.9])
if __name__ == "__main__":
    rng = np.random.default_rng(5); N = 4
    A = {}
    for i in range(N):
        for j in range(i): x = rng.normal(size=(3, 3)); A[i, j] = A[j, i] = x+x.T
    B2 = list(itertools.combinations(range(N), 2)); B3 = list(itertools.combinations(range(N), 3))
    print("brute force, 4 spins, orders 1,2,3:", *["%.9f" % v for v in inverse(A, N)])
    print("bonds and triangles:               ", "%.9f" % (2*sum(tr(A[p]) for p in B2)), "%.9f" % sum(bond2(A[p]) for p in B2),
          "%.9f" % (sum(bond3(A[p]) for p in B2)+sum(triangle(A[i, j], A[j, k], A[i, k]) for i, j, k in B3)))
    print("J1 alone: 3, 3/2, -3/4 against the known series:", coefficients(1, 0, 0), np.round(b[1:4], 6))
    J1, J2, D = 26.5*nK, -4*nK, Dhz*nK; c = coefficients(J1, J2, D); C = 4*pi*D
    print("Curie constant 4 pi D = %.3f nK; t, B, C = %.3f %.3f %.3f" % (C, *c))
    print("\n |T|   theta(T>0)  theta(T<0)  order 4-14 of J1, at T>0 and T<0")
    r = lambda T: sum(b[n]*J1**n/T**(n-1) for n in range(4, 15))
    for T in (3, 4, 5, 7, 10, 15): print("%4g %10.2f %10.2f %12.4f %8.4f" % (T, theta(T, c), theta(-T, c), r(T), r(-T)))
    print("\nT>0, orders 4-14 of J1 included, by Pade approximants of 3 types")
    for T in (1.2, 2, 2.6, 3, 4, 5): print("%4g" % T, *["%.3f" % theta_resummed(T, J1, J2, D, m) for m in (5, 6, 7)])
    print("\nmeasured points against theory, 1/|chi| for foils")
    th = lambda T: theta_resummed(T, J1, J2, D) if 0 < T < 4 else theta(T, c)
    for lab, pts, e in (("T>0", [p for p in plus if p[0] > 1.9], 1), ("T<0", minus, -1)):
        y = [(t+e*th(e*t))/C+e*foil for t, _, _ in pts]; d = np.array(y)-[v for _, v, _ in pts]
        print(lab, *["%.1f/%.1f" % (v, w) for (_, v, _), w in zip(pts, y)], " mean %.2f rms %.2f" % (d.mean(), (d**2).mean()**.5))
        print("    theta for a ball: measured %.2f, theory %.2f" % (np.mean([e*(C*(v-e*foil)-t) for t, v, _ in pts]), average(e)))
    print("12J1+6J2 = %.0f Hz, 4 pi D/3 = %.2f nK" % (4*c[0]/nK, C/3))
