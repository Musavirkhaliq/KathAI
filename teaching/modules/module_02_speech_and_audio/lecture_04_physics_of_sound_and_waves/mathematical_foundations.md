# Mathematical Foundations: Lecture 04

---

## 1. Wave Kinematics and Traveling Sinusoids `[THEORY]`

For a periodic acoustic wave with frequency $f$ ($\text{Hz}$), period $T$ ($\text{s}$), propagation speed $c$ ($\text{m/s}$), and wavelength $\lambda$ ($\text{m}$):

$$f = \frac{1}{T}, \qquad \lambda = c T = \frac{c}{f}$$

Defining angular frequency $\omega = 2\pi f$ ($\text{rad/s}$) and angular wavenumber $k = \frac{2\pi}{\lambda}$ ($\text{rad/m}$), a 1D progressive sinusoidal pressure wave traveling in $+x$ is:

$$p(x, t) = A \sin(\omega t - k x + \phi) = A \sin(2\pi f t - k x + \phi)$$

---

## 2. Linear Superposition and Harmonic Summation `[THEORY]`

Because acoustic pressure perturbations are small ($|p| \ll P_{\text{ambient}}$), air behaves linearly. If two waves $p_1(t) = A\sin(2\pi f t)$ and $p_2(t) = A\sin(2\pi f t + \Delta\phi)$ overlap:
- If $\Delta\phi = 0$: $p_1(t) + p_2(t) = 2A\sin(2\pi f t)$ (**constructive interference**).
- If $\Delta\phi = \pi$: $p_1(t) + p_2(t) = A\sin(2\pi f t) - A\sin(2\pi f t) = 0$ (**destructive interference**).

A periodic complex sound with fundamental frequency $f_0$ is constructed from $K$ harmonics:

$$x(t) = \sum_{k=1}^{K} A_k \sin(2\pi k f_0 t + \phi_k)$$

---

## 3. RMS Pressure, Intensity, dB SPL, and Digital dBFS `[THEORY]`

Root-mean-square acoustic pressure over time interval $[0, T]$:

$$p_{\mathrm{rms}} = \sqrt{\frac{1}{T} \int_0^T p^2(t)\,dt}$$

For a pure sinusoid $p(t) = A\sin(2\pi f t)$, $p_{\mathrm{rms}} = \frac{A}{\sqrt{2}}$.

With characteristic acoustic impedance $Z_0 = \rho_0 c$, plane-wave acoustic intensity is $I = \frac{p_{\mathrm{rms}}^2}{Z_0}$, and Sound Pressure Level (SPL) relative to $p_{\mathrm{ref}} = 20\,\mu\text{Pa}$ is:

$$L_p = 20 \log_{10}\left( \frac{p_{\mathrm{rms}}}{p_{\mathrm{ref}}} \right) \quad [\text{dB SPL}]$$

### Relative Digital Level (dBFS) for Uncalibrated Audio `[DEDUCTION]`
For a discrete normalized signal $x[n] \in [-1.0, +1.0]$ without physical Pascal calibration:

$$L_{\mathrm{dBFS}} = 20 \log_{10}\left( \sqrt{\frac{1}{N} \sum_{n=0}^{N-1} x[n]^2} \right) \quad [\text{dBFS}]$$

---

## 4. Optional Mathematical Extension: The 3D Acoustic Wave Equation `[THEORY]`

$$\nabla^2 p - \frac{1}{c^2} \frac{\partial^2 p}{\partial t^2} = 0$$

*(Provided as a reference extension; full fluid-dynamics derivation is not required for this course.)*
