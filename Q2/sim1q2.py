import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import epsilon_0, pi

#set constants
k_e = 1/(4*pi*epsilon_0)
d = 4
q = 10 * 1e-6
R = 2
N = 250
L = 12
iters = 5000

#physics
x = np.linspace(-L/2,L//2,N)
y = np.linspace(-L/2,L//2,N)
dx = x[1]-x[0]
dy = y[1]-y[0]
X, Y = np.meshgrid(x,y)
insideSphere = (X**2 + Y**2) <= R**2

chargePoint = (np.abs(X - d) < dx) & (np.abs(Y) < dx)

r_q = np.sqrt((X - d)**2 + Y**2)
r_q[r_q == 0] = dx # Prevent division by zero
V = k_e * q / r_q #array of analytical solutions due to real charge

V[insideSphere] = 0

#numerical loop
for _ in range(iters):
    V_old = V.copy()
    
    #8 neighbor potentials (same as Q1)
    commonEdge = (V_old[2:, 1:-1] + V_old[:-2, 1:-1] + V_old[1:-1, 2:] + V_old[1:-1, :-2]) 
    commonVertex = (V_old[2:, 2:] + V_old[:-2, :-2] + V_old[2:, :-2] + V_old[:-2, 2:])

    V[1:-1, 1:-1] = (4 * commonEdge + commonVertex)/20
    
    #reapply DBCs and charge point
    V[insideSphere] = 0
    V[chargePoint] = k_e * q / dx

    # #keep outer boundaries fixed to the point charge potential
    # V[0, :] = k_e * q / np.sqrt((x - d)**2 + (-L//2)**2)
    # V[-1, :] = k_e * q / np.sqrt((x - d)**2 + (L//2)**2)
    # V[:, 0] = k_e * q / np.sqrt((-L//2 - d)**2 + y**2)
    # V[:, -1] = k_e * q / np.sqrt((L//2 - d)**2 + y**2)

    if np.max(np.abs(V - V_old)) < 1e-6:
        break


dVy, dVx = np.gradient(V, dy, dx)
Ex, Ey = -dVx, -dVy

theta = np.linspace(0, 2*np.pi, 360)
xSurface = R*np.cos(theta)
ySurface = R*np.sin(theta)
rOutside = R + dx
xAboveSurface = rOutside*np.cos(theta)
yAboveSurface = rOutside*np.sin(theta)

V_plot  = np.where(insideSphere, np.nan, V)
Ex_plot = np.where(insideSphere, np.nan, Ex)
Ey_plot = np.where(insideSphere, np.nan, Ey)

#plot 1: equipotential contours
plt.figure(figsize=(6, 6))
cf = plt.contourf(X, Y, V_plot, levels=50, cmap='RdBu_r')
plt.contour(X, Y, V_plot, levels=30, colors='black', linewidths=0.5)
plt.colorbar(cf, label='Electric Potential $V$')
plt.gca().add_patch(plt.Circle((0, 0), R, color='gray', alpha=0.6, label='Conductor'))
plt.scatter(d, 0, color='red', zorder=5, label=f'Q = {q*1e6:.0f} μC')
plt.xlabel('$x$'); plt.ylabel('$y$')
plt.title('Equipotential Contours')
plt.axis('equal'); plt.legend(); plt.tight_layout()
plt.savefig('q2_equipotential.png', dpi=500)
plt.show()

#plot 2: electric field lines
plt.figure(figsize=(6, 6))
plt.streamplot(x, y, Ex_plot, Ey_plot, color='black', density=1.5, linewidth=0.8, arrowsize=1.2)
plt.gca().add_patch(plt.Circle((0, 0), R, color='gray', alpha=0.6))
plt.scatter(d, 0, color='red', zorder=5, label=f'Q = {q*1e6:.0f} μC')
plt.xlabel('$x$'); plt.ylabel('$y$')
plt.title('Electric Field Lines')
plt.axis('equal'); plt.legend(); plt.tight_layout()
plt.savefig('q2_fieldlines.png', dpi=500)
plt.show()


#plot 3: Charge density on the surface of the sphere

#ajusting points to be taken closer to the sphere for better accuracy
ix = np.clip(np.round((xAboveSurface-x[0])/dx).astype(int), 0, N-1)
iy = np.clip(np.round((yAboveSurface-y[0])/dy).astype(int), 0, N-1)
En = Ex[iy, ix]*np.cos(theta)+Ey[iy, ix]*np.sin(theta)

sigma = epsilon_0 * En

plt.figure(figsize=(6, 4))
plt.plot(np.degrees(theta), sigma * 1e6, color='blue', linewidth=1.5)
plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
plt.title('Induced Surface Charge Density on Sphere')
plt.xlabel('$\\theta$ (degrees)')
plt.ylabel('$\\sigma$ (μC/m²)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('q2_sigma.png', dpi=300)
plt.show()
