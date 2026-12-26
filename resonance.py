"""Silver in 0 field: the moments m_2, m_4 of the resonance line, with weight
chi''/nu, and the line itself, in the approximation of a Gaussian memory."""
import numpy as np, itertools
from scipy.special import wofz
from thermometer import kappas, P_of_T, nK, Dhz
from susceptibility import coefficients, theta, foil
J = (26.5*nK, -4*nK, Dhz*nK)
C2, C31, C32, C33 = 21.6809, 73.6715, -9.6542, 148.580
eps = np.zeros((3, 3, 3))
for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): eps[i, j, k] = 1; eps[i, k, j] = -1
def rms(T, shape=foil, j=J):
    """square root of m_2, in Hz, T of any sign"""
    x, y, d = j; c = coefficients(*j)
    k2 = 2*C2*d*d; k3 = 2*(C31*x+C32*y)*d*d+3*C33*d**3                      # D d/dD of kappa_2, kappa_3, kappa_4
    k4 = 2*(249.279*x*x+312.895*x*y+18.0362*y*y)*d*d+3*(1192.88*x-145.097*y)*d**3-4*1876.12*d**4
    return np.sqrt(8*(k2/2-k3/6/T+k4/24/T**2)*(T+theta(T, c)+4*np.pi*d*shape)/T)/nK
# order 4: M = sum of S_3, C = [H,M]/i, E = [H,C]/i, as sums of products of Pauli matrices
def B_(A): return np.einsum('...ab,ae->...eb', A, eps[:, 2, :])+np.einsum('...ab,be->...ae', A, eps[:, 2, :])
def three(A1, B1, A2, B2): return 2*(np.einsum('...ab,...cd,ace->...ebd', A1, B2, eps)+np.einsum('...ad,...cb,ace->...ebd', A2, B1, eps))
def one(A, B): return 2*np.einsum('...ab,...cb,ace->...e', A, B, eps)
def lattice(j1, j2, d, L):
    """h^2 m_2 and h^4 m_4 at T = infinity, dipolar force cut at distance L"""
    m = int(2*L); S = np.array([v for v in itertools.product(range(-m, m+1), repeat=3) if sum(v) % 2 == 0 and 0 < np.dot(v, v) <= 4*L*L+1e-9])/2
    r = np.linalg.norm(S, axis=1); q = r*r
    A = (np.eye(3)*(d/r**3+j1*(abs(q-.5) < 1e-9)+j2*(abs(q-1) < 1e-9))[:, None, None]-3*d*S[:, :, None]*S[:, None, :]/r[:, None, None]**5)/4
    B = B_(A); u = one(A, B).sum(0); s = u@u; n = len(S); key = {tuple((2*v).astype(int)): i for i, v in enumerate(S)}
    for i in range(n):
        t = three(A[i], B[i], A, B); t[i] = 0; s += (t**2).sum()/2              # 2 bonds at a site
        x = [(l, key[w]) for l in range(n) for w in [tuple((2*(S[l]-S[i])).astype(int))] if w in key]
        if x:                                                              # triangles
            l, k = np.array(x).T; s += np.einsum('nebd,nbed->', three(A[i], B[i], A[l], B[l]), three(A[i], B[i], A[k], B[k]))
    return 2*(B**2).sum(), 4*s
def fourth(L):
    """the coefficients of J1^2, J1J2, J2^2 (times D^2) and of D^4 in h^4 m_4 at T = infinity, from the traces of the same graphs, taken over
    the spins: Q_R = (1-3uu^t)/R^3, p = Tr Q^2, s = sum of p, B = convolution of Q with itself, by Fourier transform, for bigger cutoffs"""
    m = int(2*L); n = 3*m+2; g = np.arange(-m, m+1); X = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3); q = (X**2).sum(1)
    X = X[(X.sum(1) % 2 == 0) & (q > 0) & (q <= 4*L*L)]; tr = lambda *a: np.einsum('nab,nba->n', *a)
    def Q(V): q = (V**2).sum(-1); t = np.where(q, q, 1)[..., None, None]; return np.where((q > 0)[..., None, None], (np.eye(3)-3*V[..., :, None]*V[..., None, :]/t)*8/t**1.5, 0)
    I = tuple((X % n).T); q = Q(X); f = np.zeros((n, n, n, 3, 3)); f[I] = q; f = np.fft.rfftn(f, axes=(0, 1, 2)).real
    B = np.fft.irfftn(f@f, s=(n, n, n), axes=(0, 1, 2))[I]; p = tr(q, q); s = p.sum(); r = (X**2).sum(1); W = s-p-np.einsum('naa->n', B)
    def two(x, y):
        x, y = X[r == x], X[r == y]; z = x[:, None]+y[None]; k = z.any(-1); Z = Q(z)
        return (np.einsum('xyab,xyba->xy', Z-Q(y)[None], Z-Q(x)[:, None])*k).sum()/8
    return np.array([W[r == 2].sum()/4+two(2, 2), 2*two(2, 4), W[r == 4].sum()/4+two(4, 4), 17/96*s*s-(p*p).sum()/8+(p@np.einsum('naa->n', B)-tr(q@q, B).sum())/8])
def limit(f, a=3, b=4): return (b**3*f(b)-a**3*f(a))/(b**3-a**3)
def ratio(j=(26.5, -4, Dhz)): x = limit(lambda L: np.array(lattice(*j, L))); return x[1]/x[0]**2
nu = np.linspace(0, 1000, 20001)[1:]
def line(m2, k):
    """chi''/chi against nu, memory (2 pi)^2 m_2 exp(-(2 pi)^2 k t^2/2), with k = m_4/m_2-m_2"""
    return nu*np.real(1/(-1j*nu+m2*np.sqrt(np.pi/2/k)*wofz(nu/np.sqrt(2*k))))
def average(c, cut=200): m = nu <= cut; return c[m].sum()/(c/nu)[m].sum()    # average of nu, weight chi''/nu
def window(c, cut): m = nu <= cut; return ((c*nu)[m].sum()/(c/nu)[m].sum())**.5    # square root of the average of nu^2, up to the cutoff
WIDTH, SLOPE = 6.66486-1, -.213                                    # (m_4/m_2-m_2)/m_2 at T = infinity, and its relative correction in 1/T (memory.py)
def width(T): return WIDTH*rms(1e9)**2*(1+SLOPE/T)                 # m_4/m_2-m_2, in Hz^2, which does not depend on the shape
def isotopes(j1=26.5, j2=-4, d=Dhz):
    """sqrt(m_2) at T = infinity, for 2 isotopes distributed randomly, couplings proportional to the products of the moments"""
    from thermometer import g107, g109, x107, g
    u, v, w = [x107*(g107/g)**n+(1-x107)*(g109/g)**n for n in (2, 3, 4)]
    return (((w*u-v*v)*(12*j1**2+6*j2**2)/2+(2*w*u+v*v)/3*8*C2*d*d)/u)**.5
# measured by Hakonen, Nummila, Vuorinen and Lounasmaa, read by eye: |chi''| against nu at P = 0.42, with |chi| = 0.46
# in the same picture, and average of nu against P
emission = [(11, .19), (13.5, .24), (17, .27), (21, .30), (25, .29), (29, .29), (33, .31), (37, .29), (40, .26), (47, .25), (51, .23), (56, .20),
            (61, .18), (66, .17), (70, .12), (79, .10), (83, .13), (88, .09), (95, .09), (102, .06), (109, .045), (116, .065), (123, .05), (129, .03)]
chi_static = .46
mean = [(.05, 34.3), (.09, 33.0), (.135, 31.4), (.18, 29.8), (.225, 29.2), (.28, 29.3), (.34, 30.4), (.415, 29.4), (.445, 31.1), (.47, 30.8), (.485, 31.5),
        (.505, 32.2), (.525, 33.1), (.55, 34.0), (.59, 35.0)]
if __name__ == "__main__":
    s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.+0j, -1])]; N = 4; rng = np.random.default_rng(0); A = {}
    for i in range(N):
        for j in range(i): x = rng.normal(size=(3, 3)); A[i, j] = A[j, i] = x+x.T
    op = [[np.kron(np.kron(np.eye(2**i), x), np.eye(2**(N-1-i))) for x in s] for i in range(N)]
    H = sum(A[i, j][p, q]*op[i][p]@op[j][q] for i in range(N) for j in range(i) for p in range(3) for q in range(3))
    M = sum(o[2] for o in op)/2; E = H@(H@M-M@H)-(H@M-M@H)@H; g = 0
    for i in range(N): u = sum(one(A[i, j], B_(A[i, j])) for j in range(N) if j != i); g += u@u
    for t in itertools.combinations(range(N), 3):
        X = 0
        for c, p in ((0, 'ebd->ebd'), (1, 'ebd->bed'), (2, 'ebd->bde')):
            x, (y, z) = t[c], [v for v in t if v != t[c]]; X = X+np.einsum(p, three(A[x, y], B_(A[x, y]), A[x, z], B_(A[x, z])))
        g += (X**2).sum()
    print("order 4, 4 spins: brute force %.8f, graphs %.8f" % (np.trace(E@E.conj().T).real/2**N, g))
    d = rng.normal(size=(N, N, 3, 3)); D_ = 0; H = 0                          # sum rule at finite T, traceless part D_
    for i in range(N):
        for j in range(i):
            x = d[i, j]+d[i, j].T; x -= np.eye(3)*np.trace(x)/3; D_ = D_+sum(x[p, q]*op[i][p]@op[j][q] for p in range(3) for q in range(3))/4
            H = H+rng.normal()*sum(op[i][p]@op[j][p] for p in range(3))/4
    w, U = np.linalg.eigh(H+D_)
    for T in (1.3, -2.):
        p = np.exp(-w/T); p /= p.sum(); a = 0; e = w[:, None]-w[None]
        for q in range(3): a += (abs(U.conj().T@sum(o[q] for o in op)@U/2)**2*(p[None]-p[:, None])*e).sum()
        print("sum rule, T = %.1f: %.10f %.10f" % (T, a, -6*(p*np.diag(U.conj().T@D_@U).real).sum()))
    print("T = infinity: sqrt(m_2) = %.2f Hz" % rms(1e9))
    e = lambda a, b, c: limit(lambda L: np.array(lattice(a, b, c, L)))[1]
    p0 = e(0, 0, 1.); x, y, z, t = e(1, 0, 1.)-p0, e(-1, 0, 1.)-p0, e(0, 1, 1.)-p0, e(0, -1, 1.)-p0
    print("h^4 m_4 = (%.1f J1^2 + %.1f J1J2 + %.1f J2^2) D^2 + (%.1f J1 + %.1f J2) D^3 + %.1f D^4" % ((x+y)/2, e(1, 1, 1.)-p0-x-z, (z+t)/2, (x-y)/2, (z-t)/2, p0))
    print("  the same with cutoff 4: %.3f %.3f %.3f %.3f, extrapolated from 12 and 16: %.2f %.2f %.2f %.1f" % (*fourth(4), *limit(fourth, 12, 16)))
    for L in (2, 3, 4): a, b = lattice(26.5, -4, Dhz, L); print("  cutoff %g: sqrt(m_2) %.2f, m_4/m_2^2 %.3f" % (L, a**.5, b/a/a))
    r = ratio(); print("2 isotopes: sqrt(m_2) = %.2f Hz at T = infinity" % isotopes()); print("m_4/m_2^2 = %.2f, with D alone %.2f, J1 +10%% %.2f" % (r, ratio((0, 0, 1.)), ratio((29.15, -4, Dhz))))
    K = kappas(*J)
    print("sqrt(m_2) of a foil, T>0 and T<0:", *["%g: %.1f %.1f" % (T, rms(T), rms(-T)) for T in (4, 5, 7, 10, 15)])
    for f0, G, T in ((39.6, 59.6, 1), (19.8, 43.8, -4.3)):
        c = nu/((f0**2+G**2-nu**2)**2+4*G*G*nu**2); print("fit of 1990, T = %.1f: sqrt(m_2) = %.1f, up to 180 Hz %.1f" % (T, np.hypot(f0, G), window(c, 180)))
    print("average of nu: T = infinity %.1f;" % average(line(rms(1e9)**2, width(1e9))), *["P=%.2f %.1f" % (P_of_T(T, K), average(line(rms(T)**2, width(T)))) for T in (-15, -8, -6, -5, -4.5, -4)])
    print("our line, T = -4.3: sqrt(m_2) = %.1f, up to 180 Hz %.1f" % (rms(-4.3), window(line(rms(-4.3)**2, width(-4.3)), 180)))
    T = -4.31; c = line(rms(T)**2, width(T)); y = np.interp([a for a, _ in emission], nu, c); q = np.array([b for _, b in emission])/chi_static
    print("P = %.2f: maximum of chi''/chi %.2f at %.0f Hz, distance to the points %.3f" % (P_of_T(T, K), c.max(), nu[c.argmax()], np.mean((y-q)**2)**.5))
    print(*["%g %.2f/%.2f" % (a, b, z) for (a, _), b, z in zip(emission, q, y)])
