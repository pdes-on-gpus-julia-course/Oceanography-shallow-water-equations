# Numerical method

The solver uses a staggered Arakawa C-grid. Water depth `h`, bed elevation `B`
and surface elevation `ζ = h + B` are stored at cell centres. Velocities `Vx, Vy`
and discharges `qx, qy` are stored on the cell faces.

The shallow-water equations are

$$
\partial_t h + \nabla\cdot\mathbf q = 0,
\qquad
\partial_t\mathbf q + \nabla\cdot(\mathbf q\otimes\mathbf V)
= -gh\nabla\zeta.
$$

Using `q = hV` and continuity gives, for positive depth,

$$
\partial_t\mathbf V + (\mathbf V\cdot\nabla)\mathbf V = -g\nabla\zeta.
$$

Each time step has three parts:

1. Average depth to faces and discharge to centres/vertices. Compute velocity differences
   from the old state. For example, the x-advection term in the x-momentum equation is

   $$
   A_{xx}=\frac{\max(q_{xc,L},0)(V_{x,i}-V_{x,i-1})
   +\min(q_{xc,R},0)(V_{x,i+1}-V_{x,i})}{h_x\Delta x}.
   $$

   The other advection terms use the same upwind rule. Update the interior velocities
   with forward Euler, including the surface-gradient term `g∇ζ`.
2. Compute discharge from the new velocity and old depth. At an x-face,
   `qx = max(Vx, 0)*hL + min(Vx, 0)*hR`; the y-face formula is analogous.
3. Update depth from the face-flux divergence, then set `ζ = h + B`:

   $$
   h_{i,j}^{n+1}=h_{i,j}^n-\Delta t\left[
   \frac{q_{x,i+1/2,j}-q_{x,i-1/2,j}}{\Delta x}
   +\frac{q_{y,i,j+1/2}-q_{y,i,j-1/2}}{\Delta y}\right].
   $$

Normal velocity and discharge stay zero at the walls. Tangential velocity differences
at the walls are also kept zero, as in the original implementation.
The CFL step uses `c = sqrt(g*maximum(h))` and the maximum component velocities.
There is no wetting/drying treatment or positivity limiter.
