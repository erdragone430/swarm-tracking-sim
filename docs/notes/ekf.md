# Extended Kalman filter (EKF)

**Code:** `src/swarmtrack/estimation/ekf.py` (`ExtendedKalmanFilter`). The predict step is inherited from `KalmanFilter`, because the CV motion model is linear.

## What it is
A KF for a nonlinear measurement $z = h(x) + v$. It linearizes $h$ around the current estimate using the Jacobian $H = \partial h / \partial x\,|_{x^-}$ and then applies the standard KF update.

## Why we need it
The radar measures $[r, \text{az}, \text{el}]$, which are nonlinear functions of Cartesian position. One option is to convert each measurement to Cartesian and use a linear KF, but the converted noise is not Gaussian and its correlations depend on geometry. The EKF keeps the true sensor model.

## Key equations
$$y = z - h(x^-), \quad y_{\text{az}} \leftarrow \text{wrap}(y_{\text{az}})$$
$$H = \frac{\partial h}{\partial x}\Big|_{x^-}, \quad S = H P^- H^\top + R, \quad K = P^- H^\top S^{-1}$$
followed by the same Joseph-form update as the KF. `predict_measurement` returns $(h(x^-), S)$ for gating.

For the radar (with $d = p - p_{\text{radar}}$, $r = \|d\|$, $\rho = \sqrt{d_x^2+d_y^2}$):
$$\frac{\partial r}{\partial p} = \frac{d^\top}{r},\quad
\frac{\partial\,\text{az}}{\partial p} = \Big[-\tfrac{d_y}{\rho^2},\ \tfrac{d_x}{\rho^2},\ 0\Big],\quad
\frac{\partial\,\text{el}}{\partial p} = \Big[-\tfrac{d_x d_z}{r^2\rho},\ -\tfrac{d_y d_z}{r^2\rho},\ \tfrac{\rho}{r^2}\Big]$$
The derivatives with respect to velocity are zero. `tests/test_radar_jacobian.py` checks these against finite differences.

## Intuition
Close to the current estimate, $h$ looks like a plane. If the uncertainty ellipsoid is small compared with the curvature of $h$, the plane approximation is good and the EKF is close to optimal.

## Failure modes
- **Strong nonlinearity relative to $P$.** This happens close to the radar or with a large position uncertainty, for example right after initialization. Angles change a lot across the ellipsoid, the linearization is wrong, and the filter becomes inconsistent. The test `test_ukf_beats_ekf_close_to_radar` shows this.
- **Singularity directly above or below the sensor.** When $\rho \to 0$, azimuth is undefined and the Jacobian blows up through $1/\rho^2$.
- **Angle wrapping.** Without `wrap` on the azimuth innovation, a target near ±π produces an innovation of about 2π and a huge, wrong correction. Elevation lies in $[-\pi/2, \pi/2]$ and is not wrapped.
