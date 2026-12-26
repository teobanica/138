# Spin temperature and entropy in silver crystals

**Teo 2.2 and Claude 5.6**, December 2026

The nuclei of a silver crystal are spins 1/2 on a face-centered cubic lattice, coupled by exchange and dipolar forces of a few nanokelvins. They were studied experimentally at both positive and negative temperatures. We compute the first terms of the high temperature expansions, with the dipolar forces included, by counting bonds, triangles and squares, and we compare with the experiments.

Main results, with T in nanokelvins:

- The polarization P and the temperature T are related by 1/P = 0.65 |T| + 0.49 + 0.41/|T| at T > 0, and by 1/P = 0.65 |T| - 0.49 + 0.41/|T| at T < 0. The term which changes sign comes mostly from the triangles of the lattice.
- The susceptibility is proportional to 1/(T + theta), with theta = 3.53 + 3.02/T - 2.44/T^2. So the Curie-Weiss temperatures measured at T > 0 and at T < 0 should be different, as observed.
- At T < 0 the disordered state becomes unstable at T = -4.0, with entropy 0.84 ln 2, while the measured entropy at the ferromagnetic transition is (0.82 +- 0.035) ln 2.
- In 0 field, the average of the square of the resonance frequency depends only on the dipolar energy and on the susceptibility. When |T| goes to infinity its square root is 44.2 Hz, which does not depend on the exchange.
- The fourth moment of the resonance line is computed too, with its first correction at finite temperature. With a Gaussian memory function this gives the line at T < 0, with no parameter to adjust. The shape is correct, and the frequencies are too low, by about 10% for the average.

The main uncertainty comes from the exchange constants, which are not known exactly.

## Contents

The paper, as .pdf and .tex, and the programs, in Python.

| Program | Content | Section |
|---|---|---|
| `cumulants.py` | the cumulants of the energy, of orders 2, 3, 4, as sums over the lattice | 2, 3 |
| `count.py` | the numbers of bonds, triangles and squares | 2, 3 |
| `check.py` | check of the formulas for the cumulants, by brute force, for 5 spins | 3 |
| `thermometer.py` | the relation between polarization, entropy and temperature | 4, 6 |
| `susceptibility.py` | the susceptibility, and the comparison with the experiments | 5 |
| `shells.py` | the next terms of the expansions, and other exchange constants | 5, 6 |
| `meanfield.py` | the transition in the mean field theory | 6 |
| `transition.py` | the susceptibility at T < 0, and the transition | 6 |
| `resonance.py` | the moments of the resonance line in 0 field, and the line itself | 7 |
| `memory.py` | the fourth moment at finite temperature | 7 |

## Running the code

Python 3 with numpy and scipy. For instance `python3 thermometer.py`. Each program takes at most about one minute. The programs import functions from each other, so all the files should stay in the same folder.
