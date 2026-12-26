"""Exact moments of the energy of the silver nuclei, orders 2,3,4.

H = J1 sum_{first} S.S + J2 sum_{second} S.S + D sum_{pairs} (S.S-3(S.u)(S.u))/r^3
Spins 1/2 on the fcc lattice, r in units of the cube side a.
With A = M/4, H = sum_{i<j} sigma_i A_ij sigma_j, the graphs are the bonds,
the pairs of bonds, the triangles and the squares.  Closed walks are computed
by discrete Fourier transform, with the degenerate walks subtracted.
"""
import numpy as np

def cumulants(J1, J2, D, L):
    """kappa_2, kappa_3, kappa_4 per spin, dipolar force cut at distance L."""
    m = int(2*L); n = 4*m+2
    g = np.arange(-m, m+1)
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    r2 = (X*X+Y*Y+Z*Z)/4.
    ok = ((X+Y+Z) % 2 == 0) & (r2 > 0) & (r2 <= L*L+1e-9)
    V = np.stack([X[ok], Y[ok], Z[ok]], 1)/2.
    q = r2[ok]; r = np.sqrt(q)
    A = D*(np.eye(3)/r[:, None, None]**3-3*V[:, :, None]*V[:, None, :]/r[:, None, None]**5)
    A = (A+np.eye(3)*(J1*(abs(q-.5) < 1e-9)+J2*(abs(q-1) < 1e-9))[:, None, None])/4
    F = np.zeros((n, n, n, 3, 3)); I = (2*V).astype(int) % n
    F[I[:, 0], I[:, 1], I[:, 2]] = A
    f = np.fft.rfftn(F, axes=(0, 1, 2)).real          # A is even, so f is real
    w = np.full(n//2+1, 2.); w[0] = 1; w[-1] = 1      # n even: weights of the half spectrum
    f2 = f@f
    W3 = np.einsum('k,ijkab,ijkba', w, f2, f)/n**3
    W4 = np.einsum('k,ijkab,ijkba', w, f2, f2)/n**3
    AA = np.fft.irfftn(f2, s=(n, n, n), axes=(0, 1, 2))[I[:, 0], I[:, 1], I[:, 2]]
    G = A@A; S = G.sum(0)
    g1 = np.trace(G, axis1=1, axis2=2); g2 = np.einsum('nab,nba->n', G, G)
    det = np.linalg.det(A)
    cof = np.stack([np.cross(A[:, 1], A[:, 2]), np.cross(A[:, 2], A[:, 0]), np.cross(A[:, 0], A[:, 1])], 1)
    k2 = .5*g1.sum()
    k3 = -3*det.sum()+W3
    squares = (W4-2*np.trace(S@S)+g2.sum())/8
    k4 = (-g2.sum()+2*(np.trace(S@S)-g2.sum())-2*(np.trace(S)**2-(g1**2).sum())
          - 4*np.einsum('nab,nba', cof, AA)+24*squares)
    return np.array([k2, k3, k4])

if __name__ == "__main__":
    from fractions import Fraction
    print("pure exchange, exact coefficients")
    def poly(deg, idx):                                # coefficients of J1^(deg-j) J2^j
        x = np.arange(deg+1)-1.
        y = [cumulants(1, t, 0, 1)[idx] for t in x]
        return [str(Fraction(float(c)).limit_denominator(1024)) for c in np.linalg.solve(np.vander(x, deg+1, True), y)]
    for d in (2, 3, 4): print(" kappa_%d:" % d, poly(d, d-2))
    print("dipolar coefficients, cutoff L, then extrapolated in 1/L^3")
    def dip(L):
        c = lambda a, b, d: cumulants(a, b, d, L)
        k0 = c(0, 0, 1); out = [k0[0], k0[1], k0[2]]
        e = lambda a, b, d: c(a, b, d)-c(a, b, 0)-c(0, 0, d)
        p = e(1, 0, 1); q_ = e(0, 1, 1)                # J1 D^2 and J2 D^2 at order 3
        out += [p[1], q_[1]]
        # order 4: J^2 D^2 and J D^3, separated by J -> -J
        for a, b in ((1, 0), (0, 1)):
            u = e(a, b, 1)[2]; v = e(-a, -b, 1)[2]
            out += [(u+v)/2, (u-v)/2]
        u = c(1, 1, 1)-c(1, 1, 0)-c(1, 0, 1)-c(0, 1, 1)+c(1, 0, 0)+c(0, 1, 0)+c(0, 0, 1)
        out += [u[2]]
        return np.array(out)
    names = ["D^2", "D^3", "D^4", "J1D^2", "J2D^2", "J1^2D^2", "J1D^3", "J2^2D^2", "J2D^3", "J1J2D^2"]
    res = {L: dip(L) for L in (4, 8, 12, 16)}
    ex = lambda a, b: (b**3*res[b]-a**3*res[a])/(b**3-a**3)
    for i, nm in enumerate(names):
        print(" %-8s" % nm, *["%.4f" % res[L][i] for L in res], " extrapolated %.4f %.4f" % (ex(8, 12)[i], ex(12, 16)[i]))
