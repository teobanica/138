"""Brute force check of the graph formulas for kappa_2, kappa_3, kappa_4:
5 spins, random symmetric couplings, against traces of 32 x 32 matrices."""
import numpy as np, itertools
rng = np.random.default_rng(1); N = 5
s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.+0j, -1])]
O = [[np.kron(np.kron(np.eye(2**i), s[a]), np.eye(2**(N-1-i))) for a in range(3)] for i in range(N)]
A = np.zeros((N, N, 3, 3))
for i in range(N):
    for j in range(i): x = rng.normal(size=(3, 3)); A[i, j] = A[j, i] = x+x.T
H = sum(A[i, j, a, b]*O[i][a]@O[j][b] for i in range(N) for j in range(i) for a in range(3) for b in range(3))
t = lambda M: np.trace(M).real/2**N
H2 = H@H; print("traces", t(H2), t(H2@H), t(H2@H2)-3*t(H2)**2)
tr = np.trace; G = lambda i, j: A[i, j]@A[i, j]
cof = lambda a: np.array([np.cross(a[1], a[2]), np.cross(a[2], a[0]), np.cross(a[0], a[1])])
P2, P3, P4 = [list(itertools.permutations(range(N), k)) for k in (2, 3, 4)]
k2 = .5*sum(tr(G(*p)) for p in P2)
k3 = -3*sum(np.linalg.det(A[p]) for p in P2)+sum(tr(A[i, j]@A[j, k]@A[k, i]) for i, j, k in P3)
k4 = -sum(tr(G(*p)@G(*p)) for p in P2)
k4 += 2*sum(tr(G(j, i)@G(j, k))-tr(G(j, i))*tr(G(j, k)) for i, j, k in P3)
k4 -= 4*sum(tr(cof(A[i, j])@A[j, k]@A[k, i]) for i, j, k in P3)
k4 += 3*sum(tr(A[i, j]@A[j, k]@A[k, l]@A[l, i]) for i, j, k, l in P4)
print("graphs", k2, k3, k4)
