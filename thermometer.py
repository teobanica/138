"""Silver: from the couplings to kappa_n, to the relation between polarization
and temperature, and to the temperature of the ferromagnetic transition."""
import numpy as np
from math import log, sqrt, pi, factorial
from scipy.optimize import brentq
h, kB, mu0 = 6.62607e-34, 1.380649e-23, 4e-7*pi
nK = h/kB*1e9                                               # 1 Hz in nK
g107, g109, x107, a = 1.723e6, 1.981e6, .518, 4.07e-10       # Hz/T, Hz/T, abundance, m
g = x107*g107+(1-x107)*g109
Dhz = mu0/(4*pi)*h*g**2/a**3
def kappas(j1, j2, d):
    k2 = 9/8*j1**2+9/16*j2**2+21.6809*d**2
    k3 = 27/16*j1**3+27/8*j1**2*j2-9/32*j2**3+73.6715*j1*d**2-9.6542*j2*d**2+148.580*d**3
    k4 = (45/64*j1**4+18*j1**3*j2+9/4*j1**2*j2**2-81/128*j2**4+249.279*j1**2*d**2+312.895*j1*j2*d**2
          + 18.0362*j2**2*d**2+1192.88*j1*d**3-145.097*j2*d**3-1876.12*d**4)
    return k2, k3, k4
def drop(T, k, n=4):                                         # ln 2 - S, T of any sign
    return k[0]/2/T**2-(k[1]/3/T**3 if n > 2 else 0)+(k[2]/8/T**4 if n > 3 else 0)
def ent(P): return log(2)-.5*((1+P)*log(1+P)+(1-P)*log(1-P))
def T_of_drop(d, k, n=4): return brentq(lambda T: drop(T, k, n)-d, -60, -1.2)
def P_of_T(T, k, n=4): return brentq(lambda P: log(2)-ent(P)-drop(T, k, n), 1e-9, 1-1e-9)
if __name__ == "__main__":
    J1, J2, D = 26.5*nK, -4*nK, Dhz*nK
    print("1 Hz = %.5f nK; D/h = %.3f Hz; J1, J2, D = %.4f %.4f %.4f nK" % (nK, Dhz, J1, J2, D))
    k = kappas(J1, J2, D); print("kappa_2,3,4 = %.3f %.3f %.3f" % k)
    from cumulants import cumulants
    print("  direct, cutoff 8:", cumulants(J1, J2, D, 8).round(3))
    print("  exchange part:", [round(v, 3) for v in kappas(J1, J2, 0)])
    p = sqrt(k[0]); A, B, C = 1/p, k[1]/3/p**3, (k[1]**2/6/k[0]**2-k[2]/8/k[0]+k[0]/12)/p
    print("1/P = %.3f |T| +- %.3f + %.3f/|T|" % (A, B, C))
    print("local field 2 sqrt(kappa_2)/(h g) = %.1f microtesla" % (2*p*1e-9*kB/(h*g)*1e6))
    print("isotopes: kappa_2 multiplied by %.4f" % ((x107*g107**2+(1-x107)*g109**2)/g**2)**2)
    print("\n T(nK)  P(T<0)  S/ln2   P(T>0)  S/ln2")
    for T in (3.5, 3.75, 4, 5, 6, 8, 10, 15, 20):
        r = []
        for t in (-T, T): P = P_of_T(t, k); r += [P, ent(P)/log(2)]
        print("%5.2f " % T, " ".join("%7.3f" % v for v in r))
    print("\ntransition, entropy s ln 2, orders 2,3,4")
    for s in (.785, .82, .855): print(" s=%.3f" % s, ["%.3f" % T_of_drop((1-s)*log(2), k, n) for n in (2, 3, 4)])
    for P in (.44, .49, .54):
        x = brentq(lambda T: A*T-B+C/T-1/P, 2.2, 9)
        print(" P=%.2f: exact entropy %.3f, T=%.3f, 3-term formula %.3f" % (P, ent(P)/log(2), T_of_drop(log(2)-ent(P), k), -x))
    d = .18*log(2); T0 = T_of_drop(d, k)
    print("terms at T0: %.4f %.4f %.4f, sum %.4f" % (k[0]/2/T0**2, -k[1]/3/T0**3, k[2]/8/T0**4, d))
    print("sensitivity")
    for lab, q in (("J1 +10%", (1.1*J1, J2, D)), ("J1 -10%", (.9*J1, J2, D)), ("J2 = 0", (J1, 0, D)), ("J2 = -8 Hz", (J1, 2*J2, D)), ("D = 0", (J1, J2, 0))):
        print("  %-10s T = %.2f" % (lab, T_of_drop(d, kappas(*q))))
    for target in (1.9, 2.3): 
        jj = brentq(lambda j: T_of_drop(d, kappas(j*nK, -4/26.5*j*nK, D))+target, 2, 26)
        print("  T = -%.1f would need J1/h = %.1f Hz" % (target, jj))
    # orders 5 to 13 of the first neighbor exchange series: coefficients of Gonzalez, Bernu, Pierre, Messio
    c = {5: 5040, 6: 162000, 7: -14565600, 8: 563253408, 9: -17544639744, 10: 750412309248,
         11: -56646776913408, 12: 4973976625190400, 13: -421817449494804480}
    rem = lambda T: sum((n-1)*v*(J1/T)**n/4**n/factorial(n) for n, v in c.items())
    print("remainder of orders 5-13 (J1 only) at T0: %.5f, T becomes %.3f" % (rem(T0), brentq(lambda T: drop(T, k)+rem(T)-d, -20, -2.9)))
    kr = kappas(17*nK, -10*nK, mu0/(4*pi)*h*1.34e6**2/3.80e-10**3*nK)
    print("rhodium: kappas %.3f %.3f %.3f, 1/P = %.2f|T| +- %.2f" % (*kr, 1/sqrt(kr[0]), kr[1]/3/kr[0]**1.5))
