"""Silver with any exchange couplings J_R, and one more order: kappa_2,...,kappa_5
and theta_0,...,theta_3 by Fourier transform on the fcc lattice, dipolar force
cut at distance L, then extrapolated in 1/L^3.  Positions in units of a/2."""
import numpy as np, itertools
from math import log, pi
from scipy.optimize import brentq
from thermometer import nK, Dhz, ent
D = Dhz*nK
two = {(1, 1, 0): 26.5*nK, (2, 0, 0): -4*nK}
# band structure couplings of Harmon, Wang and Lindgard for silver, in nK, signs changed
band = {(1, 1, 0): 1.335, (2, 0, 0): -.193, (2, 1, 1): .193, (2, 2, 0): .031, (3, 1, 0): -.077,
        (2, 2, 2): -.118, (3, 2, 1): .009, (4, 0, 0): .055, (4, 1, 1): .008}
# local contributions, for one bond, 2 bonds at a site, triangle with A doubled; x[..., 3, 3] arrays
T = lambda *x: np.einsum('...aa', np.linalg.multi_dot(x) if x[0].ndim == 2 and len(x) > 1 else __import__('functools').reduce(np.matmul, x))
def cof(a): return np.stack([np.cross(a[..., 1, :], a[..., 2, :]), np.cross(a[..., 2, :], a[..., 0, :]), np.cross(a[..., 0, :], a[..., 1, :])], -2)
def bond(a): return (39*T(a, a)**2-13*T(a, a, a, a)+112*T(a)*np.linalg.det(a)+8*T(cof(a))*T(a, a))/45
def pair(a, b): return (-68*T(a, a)*T(b, b)+76*T(a, a, b, b)-2*(T(cof(a))*T(b, b)+T(cof(b))*T(a, a))-4*(T(cof(a), b, b)+T(cof(b), a, a))-2*T(cof(a), cof(b)))/45
def triangle(a, b, c): return ((21*T(a, a)-29*T(a)**2)*T(b, c)-96*T(a, a, b, c)+44*T(a)*T(a, b, c)+2*(T(cof(a), b)*T(c)+T(cof(a), c)*T(b)))/15
def series(J, d, L):
    m = int(2*L); n = 5*m+2
    g = np.arange(-m, m+1); X = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    s = (X**2).sum(1); X = X[(X.sum(1) % 2 == 0) & (s > 0) & (s <= 4*L*L+1e-9)]; r = np.sqrt((X**2).sum(1))/2
    j = np.array([J.get(tuple(sorted(map(abs, x), reverse=True)), 0.) for x in X.tolist()])
    V = X/2.; a = (d*(np.eye(3)/r[:, None, None]**3-3*V[:, :, None]*V[:, None, :]/r[:, None, None]**5)+np.eye(3)*j[:, None, None])/4
    I = tuple((X % n).T)
    def four(f):
        F = np.zeros((n, n, n)+f.shape[1:]); F[I] = f; return np.fft.rfftn(F, axes=(0, 1, 2)).real
    back = lambda F: np.fft.irfftn(F, s=(n, n, n), axes=(0, 1, 2))[I]
    w = np.full(n//2+1, 2.); w[0] = 1
    if n % 2 == 0: w[-1] = 1
    F = four(a); F2 = F@F; av = lambda P, Q: np.einsum('k,ijkab,ijkba', w, P, Q)/n**3
    W2, W3, W4, W5 = T(a, a).sum(), av(F2, F), av(F2, F2), av(F2@F, F2)
    B, C = back(F2), back(F2@F); p, dt, c = T(a, a), np.linalg.det(a), cof(a); a2 = a@a; S = a2.sum(0)
    k2 = W2/2; k3 = W3-3*dt.sum()
    k4 = 3*W4-10/3*W2**2+2*(p*p).sum()-4*T(c, B).sum()
    k5 = 12*W5-100/3*W2*W3+20*(T(a2, a, B)+p*T(a, B)-T(c, C)).sum()+80*W2*dt.sum()-40*(p*dt).sum()
    t0 = j.sum()/4; t1 = k2+(j**2).sum()/32; t2 = -5/9*k3+(j**3).sum()/64+5*d*d/64*(j/r**6).sum()
    sc = c.sum(0); st = T(c).sum()
    two_ = (-68*(W2**2-(p*p).sum())+76*(np.trace(S@S)-T(a2, a2).sum())-4*(st*W2-(T(c)*p).sum())-8*(np.trace(sc@S)-T(c, a2).sum())-2*(np.trace(sc@sc)-T(c, c).sum()))/45
    A1 = back(F*four(T(a))[..., None, None])                       # sum over R' of A_R' Tr(A_{R-R'})
    tri = ((21*p-29*T(a)**2)*T(B)-96*T(a2, B)+44*T(a)*T(a, B)+4*T(c, A1)).sum()/15
    square = 40/3*(W4-2*np.trace(S@S)+T(a2, a2).sum())
    return np.array([k2, k3, k4, k5, t0, t1, t2, (bond(a).sum()/2+two_/2+tri/2+square/8)/3])
def limit(J, d=D, a=6, b=8): return (b**3*series(J, d, b)-a**3*series(J, d, a))/(b**3-a**3)
def drop(T, v, n=4): return v[0]/2/T**2-v[1]/3/T**3+v[2]/8/T**4-(v[3]/30/T**5 if n == 5 else 0)     # ln 2 - S
def theta(T, v, n=3): return v[4]+v[5]/T+v[6]/T**2+(v[7]/T**3 if n == 4 else 0)
def from_entropy(s, v, n=4): return -brentq(lambda t: drop(-t, v, n)-(1-s)*log(2), 2.2, 9)
def transition(v, n=3):                                            # first instability, when coming from T = -infinity
    f = lambda t: t-theta(-t, v, n)-8*pi*D/3; g = np.linspace(20, 1.8, 2000)
    t = next(brentq(f, y, x) for x, y in zip(g, g[1:]) if f(y) < 0); return -t, 1-drop(-t, v, 4 if n == 3 else 5)/log(2)
def chi(P, v):                                                     # |chi| of a thin foil at T<0, against the polarization
    T = brentq(lambda t: drop(-t, v)-log(2)+ent(P), 2.0, 1000)
    return -1/((-T+theta(-T, v))/(4*pi*D)-1/3)
if __name__ == "__main__":
    from susceptibility import inverse                              # brute force, here extended by one order
    from math import factorial
    def brute(A, N):
        s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.+0j, -1])]
        M = [np.kron(np.kron(np.eye(2**i), x), np.eye(2**(N-1-i))) for i in range(N) for x in s]
        H = sum(A[i, j][a, b]*M[3*i+a]@M[3*j+b] for i in range(N) for j in range(i) for a in range(3) for b in range(3))
        P = [np.eye(2**N, dtype=complex)]
        for _ in range(5): P.append(P[-1]@H)
        z = [np.trace(x).real/2**N for x in P]; W = []
        for n in range(5):
            Q = [sum(P[p]@x@P[n-p] for p in range(n+1)) for x in M]
            W.append((-1)**n/factorial(n+1)/2**N*np.array([[np.sum(l*y.T).real for y in M] for l in Q]))
        X = []; Y = [np.eye(3*N)]
        for n in range(5): X.append(W[n]-sum((-1)**k/factorial(k)*z[k]*X[n-k] for k in range(1, n+1)))
        for n in range(1, 5): Y.append(-sum(X[k]@Y[n-k] for k in range(1, n+1)))
        return z[5]-10*z[2]*z[3], np.trace(Y[4].reshape(N, 3, N, 3).sum((0, 2)))
    rng = np.random.default_rng(7); N = 4; A = {}
    for i in range(N):
        for j in range(i): x = rng.normal(size=(3, 3)); A[i, j] = A[j, i] = x+x.T
    V = range(N); q = sum(bond(A[e]) for e in itertools.combinations(V, 2))
    q += sum(pair(A[i, j], A[i, k]) for i in V for j, k in itertools.combinations([v for v in V if v != i], 2))
    q += sum(triangle(A[i, j], A[j, k], A[k, i]) for i, j in itertools.combinations(V, 2) for k in V if k not in (i, j))
    q += sum(40/3*T(A[0, i], A[i, j], A[j, k], A[k, 0]) for i, j, k in ((1, 2, 3), (1, 3, 2), (2, 1, 3)))
    print("order 4 of the inverse susceptibility, 4 spins: brute force %.8f, graphs %.8f" % (brute(A, N)[1], q))
    print("J1 alone, kappa_5 = -5040/1024 and theta_3 = 3/64:", series({(1, 1, 0): 1.}, 0., 1)[[3, 7]])
    for lab, J in (("J1, J2 from the literature", two), ("band structure, 9 couplings", band), ("without J3", {k: x for k, x in band.items() if k != (2, 1, 1)})):
        v = limit(J); print("\n"+lab); print("  kappa_2..5 = %.3f %.3f %.3f %.2f, theta_0..3 = %.3f %.3f %.3f %.3f" % tuple(v))
        print("  T for S/ln2 = .785 .82 .855: order 4", *["%.2f" % from_entropy(s, v) for s in (.785, .82, .855)], " order 5 %.2f" % from_entropy(.82, v, 5))
        print("  transition, T and S/ln2: order 3 %.2f %.3f, order 4 %.2f %.3f" % (*transition(v), *transition(v, 4)))
        from susceptibility import plus, minus
        from transition import zero, five
        rms = lambda x: np.mean(np.square(x))**.5
        f = lambda q, e: rms([e*((e*t+theta(e*t, v))/(4*pi*D)-1/3)-y for t, y, _ in q if t >= 4])
        print("  distance to the measured points: 1/|chi| at T>0 %.2f, at T<0 %.2f; |chi| against P %.3f" % (
            f(plus, 1), f(minus, -1), rms([chi(P, v)-y for P, y in zero+five if P < .39])))
        print("  |chi| against P, field 0 only: %.3f; next term of 1/P: %.2f/T^2" % (rms([chi(P, v)-y for P, y in zero if P < .39]),
            (v[3]/30/v[0]+5*v[1]**3/54/v[0]**3-v[1]*v[2]/8/v[0]**2-v[1]/36)/v[0]**.5))
