"""Mean field: largest eigenvalue of the Fourier transform of the couplings.
Dipolar sums by the method of Ewald, wave vectors in units of 2 pi/a."""
import numpy as np
from math import erfc, sqrt, pi, exp
from thermometer import nK, Dhz
J1, J2, D = 26.5*nK, -4*nK, Dhz*nK
al = 2.2
g = np.arange(-8, 9)/2.; X = np.array(np.meshgrid(g, g, g)).reshape(3, -1).T
r2 = (X**2).sum(1); R = X[(np.round(2*X.sum(1)) % 2 == 0) & (r2 > 0) & (r2 < 16)]; d = np.sqrt((R**2).sum(1))
B = np.array([erfc(al*x)/x**3+2*al/sqrt(pi)*exp(-(al*x)**2)/x**2 for x in d])
C = np.array([3*erfc(al*x)/x**5+2*al/sqrt(pi)*(2*al**2+3/x**2)*exp(-(al*x)**2)/x**2 for x in d])
g = np.arange(-4, 5); K = np.array(np.meshgrid(g, g, g)).reshape(3, -1).T
K = K[(K % 2 == K[:, :1] % 2).all(1)]
def M(k):
    k = np.array(k, float); c = np.cos(2*pi*R@k)
    m = np.eye(3)*(B*c).sum()-np.einsum('n,na,nb', C*c, R, R)-np.eye(3)*4*al**3/(3*sqrt(pi))
    q = 2*pi*(K+k); q2 = (q**2).sum(1); m += np.einsum('n,na,nb', 16*pi*np.exp(-q2/4/al**2)/q2, q, q)
    f = np.cos(pi*k); e = np.cos(2*pi*k)
    return D*m+np.eye(3)*(4*J1*(f[0]*f[1]+f[1]*f[2]+f[2]*f[0])+2*J2*e.sum())
if __name__ == "__main__":
    e = 1e-5
    for n, k in (("k->0 along 001", (0, 0, e)), ("k->0 along 111", (e, e, e)), ("X", (0, 0, 1)), ("W", (1, .5, 0)), ("L", (.5, .5, .5))):
        print("%-15s eigenvalues/4 (nK):" % n, (np.linalg.eigvalsh(M(k))/4).round(3))
    print("closed formula (12 J1+6 J2+32 pi D/3)/4 = %.3f nK" % ((12*J1+6*J2+32*pi*D/3)/4))
    rng = np.random.default_rng(0)
    print("largest over 4000 random wave vectors: %.3f nK" % max(np.linalg.eigvalsh(M(k))[-1]/4 for k in rng.uniform(-1, 1, (4000, 3))))
