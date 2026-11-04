The solver uses an **Arakawa C-grid**, **upwind advection**, and **explicit time stepping**.

The physical variables are:

- $h(x,y,t)$: water depth;
- $B(x,y)$: bed elevation (fixed in time);
- $\zeta=h+B$: free-surface elevation;
- $\mathbf V=(V_x,V_y)$: horizontal velocity;
- $\mathbf q=h\mathbf V=(q_x,q_y)$: discharge per unit width;
- $g$: gravitational acceleration.

The SWE read:

$$
\underbrace{\frac{\partial h}{\partial t}+\nabla\cdot\mathbf q=0}_{\text{mass conservation}},
\qquad
\underbrace{\frac{\partial\mathbf q}{\partial t}+\nabla\cdot(\mathbf q\otimes\mathbf V)=-gh\nabla\zeta}_{\text{momentum balance}}.
$$

Substitute $\mathbf q=h\mathbf V$ into the momentum equation and apply the product rule:

$$
h\frac{\partial\mathbf V}{\partial t}
+\mathbf V\underbrace{\left(\frac{\partial h}{\partial t}+\nabla\cdot(h\mathbf V)\right)}_{=0\text{ by mass conservation}}
+h(\mathbf V\cdot\nabla)\mathbf V
=-gh\nabla\zeta.
$$

For $h>0$, divide by $h$:

$$
\boxed{\frac{\partial\mathbf V}{\partial t}+(\mathbf V\cdot\nabla)\mathbf V=-g\nabla\zeta.}
$$

Writing the two components explicitly gives:

$$
\begin{aligned}
\frac{\partial V_x}{\partial t}
&=-\frac{q_x}{h}\frac{\partial V_x}{\partial x}
  -\frac{q_y}{h}\frac{\partial V_x}{\partial y}
  -g\frac{\partial\zeta}{\partial x},\\[4pt]
\frac{\partial V_y}{\partial t}
&=-\frac{q_x}{h}\frac{\partial V_y}{\partial x}
  -\frac{q_y}{h}\frac{\partial V_y}{\partial y}
  -g\frac{\partial\zeta}{\partial y}.
\end{aligned}
$$

The normal velocity is zero at each impermeable wall. We therefore update only the interior faces.


Consider a one-dimensional advection term $u\,\partial_x f$.

- If $u>0$, the flow moves to the right: use a **backward** difference $(f_i-f_{i-1})/\Delta x$.
- If $u<0$, the flow moves to the left: use a **forward** difference $(f_{i+1}-f_i)/\Delta x$.

We can combine both cases by defining:

$$
u^+=\max(u,0),\qquad u^-=\min(u,0).
$$

To update $V_x$ at an interior vertical face, we use the discharge interpolated to the **cell centers on either side** of that face:

$$
\boxed{
A_{xx}=
\frac{\max(q_{xc,L},0)(V_{x,i}-V_{x,i-1})
+\min(q_{xc,R},0)(V_{x,i+1}-V_{x,i})}
{h_x\Delta x}.
}
$$

Here $L$ and $R$ refer to the cell centers to the left and right of the face. Dividing by the face depth $h_x$ converts discharge into a transport coefficient with units of velocity.

We must discretize:

$$
\frac{\partial V_x}{\partial t}
=-\underbrace{\frac{q_x}{h}\partial_x V_x}_{A_{xx}}
-\underbrace{\frac{q_y}{h}\partial_y V_x}_{A_{xy}}
-\underbrace{g\partial_x\zeta}_{G_x}.
$$

`qxc` contains the discharge at the neighboring cell centers, and `dVxx` contains the backward and forward velocity differences:

```julia
(max(qxc[1:end-1, :], 0) * dVxx[1:end-1, :] +
 min(qxc[2:end, :], 0) * dVxx[2:end, :]) / (hx * dx)
```


Because $\zeta$ is stored at cell centers, its $x$ derivative at an interior vertical face is:

$$
G_x=g\frac{\zeta_{i+1,j}-\zeta_{i,j}}{\Delta x}.
$$

In Julia:

```julia
g * (ζ[2:end, :] - ζ[1:end-1, :]) / dx
```

Using a forward Euler step:

$$
\boxed{V_x^{n+1}=V_x^n-\Delta t(A_{xx}+A_{xy}+G_x).}
$$

After updating the velocities, we reconstruct the discharge using:

$$
\mathbf q=h\mathbf V.
$$

We again apply **upwinding**, now to select the water depth on the side from which the water comes.

For a vertical face with depth $h_L$ on the left and $h_R$ on the right:

$$
q_x=\begin{cases}
V_xh_L, & V_x\geq0,\\
V_xh_R, & V_x<0.
\end{cases}
$$

Equivalently:

$$
\boxed{q_x=\max(V_x,0)h_L+\min(V_x,0)h_R.}
$$



For a horizontal face with depth $h_B$ below and $h_T$ above:

$$
\boxed{q_y=\max(V_y,0)h_B+\min(V_y,0)h_T.}
$$


The discharge through each boundary wall remains zero because the normal velocity there is zero.

Return to the continuity equation:

$$
\frac{\partial h}{\partial t}
=-\frac{\partial q_x}{\partial x}-\frac{\partial q_y}{\partial y}.
$$

For a cell $(i,j)$, the discharge values are already located on its four faces. The discrete divergence is:

$$
\nabla\cdot\mathbf q\approx
\frac{q_{x,i+1/2,j}-q_{x,i-1/2,j}}{\Delta x}
+\frac{q_{y,i,j+1/2}-q_{y,i,j-1/2}}{\Delta y}.
$$

A forward Euler step gives:

$$
\boxed{
h_{i,j}^{n+1}=h_{i,j}^n-\Delta t\left[
\frac{q_{x,i+1/2,j}-q_{x,i-1/2,j}}{\Delta x}
+\frac{q_{y,i,j+1/2}-q_{y,i,j-1/2}}{\Delta y}
\right].}
$$


The time step is chosen using a CFL condition based on $c=\sqrt{g\max(h)}$ and the maximum velocities. This provides a stability restriction, not a guarantee of non-negative depth.

