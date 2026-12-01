# Mathematical Foundations: Lecture 05

**Scope Note**: Develops fundamental frequency $F_0$, conceptual Source-Filter factorization $S(f)=E(f)H(f)R(f)$, and ideal closed-open tube standing-wave formulas. Spectral multiplication/convolution and digital filter design are deferred to Module 03.

---

## 1. Fundamental Frequency and Glottal Period `[THEORY]`

If vocal fold oscillation repeats every $T_0$ seconds, the fundamental frequency is:

$$F_0 = \frac{1}{T_0} \quad [\text{Hz}]$$

For example, $T_0 = 8\text{ ms} = 0.008\text{ s}$ yields $F_0 = 1 / 0.008 = 125\text{ Hz}$.

---

## 2. Conceptual Source-Filter Factorization `[THEORY]`

Under the simplified linear approximation:

$$S(f) = E(f) \, H(f) \, R(f)$$

- $E(f)$: Excitation spectrum (harmonic train or turbulent noise).
- $H(f)$: Vocal tract transfer response (determined by cavity geometry).
- $R(f)$: Lip/nostril radiation characteristic.

---

## 3. Closed-Open Uniform Tube Standing Waves `[THEORY]`

Consider a lossless uniform cylindrical tube of length $L$ closed at $x = 0$ (glottis) and open at $x = L$ (lips):
- At $x = 0$ (rigid boundary): particle velocity is zero (velocity node / pressure antinode).
- At $x = L$ (open to free air): acoustic pressure is zero (pressure node / velocity antinode).

The longest standing wave fitting these boundary conditions has one-quarter of its wavelength inside length $L$: $\lambda_1 / 4 = L \implies \lambda_1 = 4L$. Higher modes add half-wavelengths, so only odd quarter-wavelengths fit:

$$\lambda_n = \frac{4L}{2n - 1} \qquad (n = 1, 2, 3, \dots)$$

Using $F_n = c / \lambda_n$:

$$F_n = \frac{(2n - 1) c}{4 L}$$

For $L = 0.17\text{ m}$ and $c = 343\text{ m/s}$:
- $F_1 = \frac{1 \times 343}{4 \times 0.17} = \frac{343}{0.68} \approx 504\text{ Hz}$
- $F_2 = 3 \times 504.4 \approx 1,513\text{ Hz}$
- $F_3 = 5 \times 504.4 \approx 2,522\text{ Hz}$
- $F_4 = 7 \times 504.4 \approx 3,531\text{ Hz}$
