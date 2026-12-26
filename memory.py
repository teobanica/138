"""Silver in 0 field: the fourth moment m_4 of the resonance line at finite
temperature, X h^4 m_4 = B_0-B_1/T+..., with B_0 = 4<C^2>/N and B_1 = 4<HC^2>/N,
where C = [H,[H,M]], and the width m_4/m_2-m_2 of the memory function.  The couplings
are cut at distance L, then we extrapolate in 1/L^3."""
import numpy as np, itertools
from thermometer import nK, Dhz
from resonance import C2, C31, C32, C33, eps, limit
J1, J2, D = 26.5*nK, -4*nK, Dhz*nK
def B_(A, q): return np.einsum('...ab,ae->...eb', A, eps[:, q, :])+np.einsum('...ab,be->...ae', A, eps[:, q, :])
def one(A, B): return 2*np.einsum('...ab,...cb,ace->...e', A, B, eps)
def three(A1, B1, A2, B2): return 2*(np.einsum('...ab,...cd,ace->...ebd', A1, B2, eps)+np.einsum('...ad,...cb,ace->...ebd', A2, B1, eps))
def triple(A, B, C, q):
    """coefficients of C on 3 sites, with couplings A, B, C for the pairs 12, 13, 23"""
    a, b, c = B_(A, q), B_(B, q), B_(C, q)
    return three(A, a, B, b)+np.einsum('...bac->...abc', three(A, a, C, c))+np.einsum('...cab->...abc', three(B, b, C, c))
def same(A, F): return -np.einsum('pq,pax,qby,...abc,...xyc->...', A, eps, eps, F, F, optimize=True)
def couplings(V, L):                                               # V in units of a/2
    s = (V**2).sum(-1); ok = (s > 0) & (s <= 4*L*L) & (s % 2 == 0); t = np.where(ok, s, 1)
    A = (np.eye(3)-3*V[..., :, None]*V[..., None, :]/t[..., None, None])*(8*D/t**1.5)[..., None, None]
    return (A+np.eye(3)*(J1*(s == 2)+J2*(s == 4))[..., None, None])*ok[..., None, None]/4
def lattice(L):
    """h^2 m_2, B_0 and B_1, for a ball"""
    ball = lambda r: np.array([v for v in itertools.product(range(-int(r), int(r)+1), repeat=3) if sum(v) % 2 == 0 and 0 < np.dot(v, v) <= r*r])
    S = ball(2*L); A = couplings(S, L); u = [one(A, B_(A, q)).sum(0) for q in range(3)]
    m2 = b0 = b1 = 0
    for q in range(3): m2 += 2*(B_(A, q)**2).sum(); b0 += u[q]@u[q]; b1 += u[q]@A.sum(0)@u[q]
    for x in ball(4*L):                                            # pairs of sites 0, x, up to symmetry
        if not x[0] >= x[1] >= x[2] >= 0: continue
        w = 2**np.count_nonzero(x)*len(set(itertools.permutations(x.tolist())))
        Y = np.unique(np.vstack((S, S+x)), axis=0); Y = Y[Y.any(1) & (Y != x).any(1)]
        if x@x > 4*L*L: Y = Y[((Y**2).sum(1) <= 4*L*L) & (((Y-x)**2).sum(1) <= 4*L*L)]
        if not len(Y): continue
        a = couplings(x, L); n = len(Y); K = couplings(Y[:, None]-Y[None], L).transpose(0, 2, 1, 3).reshape(3*n, 3*n)
        for q in range(3):
            F = triple(a, couplings(Y, L), couplings(Y-x, L), q); G = F.transpose(1, 2, 0, 3).reshape(9, 3*n)
            b0 += w*(F**2).sum()/6; b1 += w*(np.einsum('c,ab,nabc->', u[q], a, F)+same(a, F).sum()/2+((G@K)*G).sum()/2)
    return np.array([m2, 4*b0, 4*b1])/3
if __name__ == "__main__":
    s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.+0j, -1])]; N = 5; rng = np.random.default_rng(0); A = np.zeros((N, N, 3, 3))
    for i in range(N):
        for j in range(i): x = rng.normal(size=(3, 3)); A[i, j] = A[j, i] = x+x.T
    op = [[np.kron(np.kron(np.eye(2**i), x), np.eye(2**(N-1-i))) for x in s] for i in range(N)]
    H = sum(A[i, j][p, q]*op[i][p]@op[j][q] for i in range(N) for j in range(i) for p in range(3) for q in range(3))
    M = sum(o[2] for o in op)/2; E = H@(H@M-M@H)-(H@M-M@H)@H
    u = one(A, B_(A, 2)).sum(1); F = lambda i, j, k: triple(A[i, j], A[i, k], A[j, k], 2); g = np.einsum('ia,ijab,jb', u, A, u)
    for i, j in itertools.combinations(range(N), 2):
        for k in set(range(N))-{i, j}:
            f = F(i, j, k); g += 2*np.einsum('c,ab,abc', u[k], A[i, j], f)+same(A[i, j], f)
            for l in set(range(N))-{i, j}: g += np.einsum('abc,abd,cd', f, F(i, j, l), A[k, l])
    print("<HC^2>, 5 spins: brute force %.6f, graphs %.6f" % (np.trace(H@E@E).real/2**N, g))
    a0 = 8*C2*D*D; a1 = (2*C31*J1+2*C32*J2+3*C33*D)/6/C2; t0 = 3*J1+1.5*J2; d = 4*np.pi*D/3; old = None
    for L in (1, 2, 3, 4):
        v = lattice(L); print("cutoff %d: h^2 m_2 %.4f, B_0 %.4f, B_1 %.4f" % (L, *v), flush=True)
        if old is not None:
            a, b, c = (L**3*v-(L-1)**3*old)/(L**3-(L-1)**3); w = b/a-a; z = b/a*(a1-c/b)-a*(t0-a1)
            print("  limit: B_0 %.2f, B_1 %.1f, B_1/B_0 %.4f; h^2(m_4/m_2-m_2) = %.2f %+.2f/T, relative %.3f/T" % (b, c, c/b, w, z, z/w))
            print("  m_4, relative correction: ball %.2f/T, foil %.2f/T" % (t0-c/b, t0-c/b-d*(1+a*a/b)))
        old = v
