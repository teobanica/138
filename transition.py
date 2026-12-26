"""Silver at T<0: the susceptibility as function of the polarization, and the
transition, as the first instability of the expansion of order 3."""
import numpy as np, itertools
from math import factorial, log, pi
from scipy.optimize import brentq
from thermometer import kappas, drop, ent, P_of_T, nK, Dhz
from susceptibility import coefficients, theta, foil
J1, J2, D = 26.5*nK, -4*nK, Dhz*nK
# measured by Hakonen, Nummila, Vuorinen and Lounasmaa on thin foils, read by eye from their figure: P, |chi|
zero = [(.26, .38), (.34, .59), (.36, .69), (.41, .75), (.44, .89), (.47, .96), (.48, .97), (.51, .98), (.52, 1.01), (.55, 1.01), (.59, 1.03), (.67, 1.03)]
five = [(.24, .43), (.31, .59), (.38, .74), (.41, .82), (.45, .90), (.49, .95), (.52, 1.01), (.55, 1.05), (.58, 1.05), (.62, 1.07), (.64, 1.09)]
def chi(P, q=(J1, J2, D)):
    """|chi| of a thin foil at T<0, as function of the polarization"""
    k = kappas(*q); T = brentq(lambda T: drop(-T, k)-log(2)+ent(P), 2.2, 1000)
    return -1/((-T+theta(-T, coefficients(*q)))/(4*pi*q[2])+foil)
def transition(q=(J1, J2, D)):
    """T, S/ln 2, P at the first instability, |T| = theta + 8 pi D/3"""
    c = coefficients(*q); k = kappas(*q)
    T = -brentq(lambda t: t-theta(-t, c)-8*pi*q[2]/3, 1.8, 9)
    return T, 1-drop(T, k)/log(2), P_of_T(T, k)
# dependence on the wave vector: contributions of a bond, and of a triangle, before summing over the sites
s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.+0j, -1])]
def blocks(A, N):
    M = [np.kron(np.kron(np.eye(2**i), m), np.eye(2**(N-1-i))) for i in range(N) for m in s]
    H = sum(A[i, j][a, b]*M[3*i+a]@M[3*j+b] for i in range(N) for j in range(i) for a in range(3) for b in range(3))
    P = [np.eye(2**N, dtype=complex)]
    for _ in range(3): P.append(P[-1]@H)
    W = []
    for n in range(4):
        L = [sum(P[p]@x@P[n-p] for p in range(n+1)) for x in M]
        W.append((-1)**n/factorial(n+1)/2**N*np.array([[np.sum(l*y.T).real for y in M] for l in L]))
    z = [(-1)**n/factorial(n)*np.trace(P[n]).real/2**N for n in range(4)]
    X = []; Y = [np.eye(3*N)]
    for n in range(4): X.append(W[n]-sum(z[k]*X[n-k] for k in range(1, n+1)))
    for n in range(1, 4): Y.append(-sum(X[k]@Y[n-k] for k in range(1, n+1)))
    return Y
def waves(L, J={(1, 1, 0): J1, (2, 0, 0): J2}):
    """function k -> matrices of order 2 and 3, wave vectors in units of 2 pi/a, sums cut at distance L"""
    m = int(2*L)
    S = np.array([v for v in itertools.product(range(-m, m+1), repeat=3) if sum(v) % 2 == 0 and 0 < np.dot(v, v) <= 4*L*L+1e-9])/2
    def A(R):
        q = R@R; return (D*(np.eye(3)/q**1.5-3*np.outer(R, R)/q**2.5)+np.eye(3)*J.get(tuple(sorted(np.abs(2*R).astype(int).tolist(), reverse=True)), 0))/4
    A = [A(R) for R in S]; B = [blocks({(1, 0): a}, 2) for a in A]
    idx = [(i, j) for i in range(3) for j in range(i, 3)]; bas = []
    for i, j in idx: x = np.zeros((3, 3)); x[i, j] = x[j, i] = 1; bas.append(x)
    f = lambda a, b, c: blocks({(1, 0): a, (2, 0): b, (2, 1): c}, 3)[3][:3]
    o = np.zeros((3, 3)); O = [[f(x, o, o) for x in bas], [f(o, x, o) for x in bas], [f(o, o, x) for x in bas]]
    F = np.array([[[f(bas[i], bas[j], bas[k])-O[0][i]-O[1][j]-O[2][k] for k in range(6)] for j in range(6)] for i in range(6)])
    key = {tuple((2*R).astype(int)): i for i, R in enumerate(S)}
    t = np.array([(i, j, key[u]) for i in range(len(S)) for j in range(len(S)) for u in [tuple((2*(S[j]-S[i])).astype(int))] if u in key])
    v = np.array([[a[i, j] for i, j in idx] for a in A])
    Y = np.einsum('na,nb,nc,abcxy->nxy', v[t[:, 0]], v[t[:, 1]], v[t[:, 2]], F, optimize=True)
    def phi(k):
        c = np.cos(2*pi*S@k)
        p = [sum(b[n][:3, :3]+x*b[n][:3, 3:] for b, x in zip(B, c)) for n in (2, 3)]
        p[1] = p[1]+(Y[:, :, :3].sum(0)+np.einsum('n,nxy->xy', c[t[:, 0]], Y[:, :, 3:6])+np.einsum('n,nxy->xy', c[t[:, 1]], Y[:, :, 6:]))/2
        return p
    return phi
def exchange(k, J):
    """Fourier transform of the exchange couplings, times the identity"""
    V = {w for v in J for p in itertools.permutations(v) for w in itertools.product(*[(x, -x) for x in p])}
    return np.eye(3)*sum(J[tuple(sorted(map(abs, v), reverse=True))]*np.cos(pi*np.dot(v, k)) for v in V)
if __name__ == "__main__":
    c = coefficients(J1, J2, D); k = kappas(J1, J2, D); C = 4*pi*D
    print("1/chi = +- %.3f/P + %.3f for foils; constant from the couplings alone: %.2f - 1/3, corrected: %.2f - 1/3" % (
        k[0]**.5/C, (c[0]-k[1]/3/k[0])/C+foil, c[0]/C, (c[0]-k[1]/3/k[0])/C))
    print("measured |chi| against theory, below the transition")
    for lab, q in (("field 0", zero), ("field 5 microtesla", five)):
        q = [p for p in q if p[0] < .46]; print("  "+lab, *["%.2f/%.2f" % (y, chi(P)) for P, y in q], " mean %+.2f" % np.mean([chi(P)-y for P, y in q]))
    print("transition: T, S/ln 2, P")
    for lab, q in (("silver", (J1, J2, D)), ("J1 alone", (J1, 0, 0)), ("D = 0", (J1, J2, 0)), ("J1 +10%", (1.1*J1, J2, D)), ("J1 -10%", (.9*J1, J2, D)),
                   ("J2 = 0", (J1, 0, D)), ("J2 = -8 Hz", (J1, 2*J2, D))): print("  %-10s %.2f %.3f %.3f" % (lab, *transition(q)))
    from meanfield import M
    from shells import band
    two = {(1, 1, 0): J1, (2, 0, 0): J2}
    for lab, J, L in (("J1 and J2", two, 2), ("9 couplings", band, 2.2)):
        phi = waves(L, J)
        def first(k):
            m = (M(k)+exchange(k, J)-exchange(k, two))/4; p = phi(np.array(k, float)); f = lambda t: np.linalg.eigvalsh(-t*np.eye(3)+m-p[0]/t+p[1]/t**2)[-1]
            g = np.linspace(9, 2.2, 200)
            for a, b in zip(g, g[1:]):
                if f(b) > 0: return -brentq(f, b, a)
            return 0
        print("temperature of the first instability, by wave vector, %s, sums cut at distance %g" % (lab, L))
        for q in ((1e-4, 0, 0), (1e-4, 1e-4, 1e-4), (.05, 0, 0), (.1, 0, 0), (.1, .1, 0), (.1, .1, .1), (.2, 0, 0)): print("  ", q, "%.3f" % first(q))
        rng = np.random.default_rng(0); print("   lowest over 300 random wave vectors: %.3f" % min(first(q) for q in rng.uniform(-1, 1, (300, 3))))
