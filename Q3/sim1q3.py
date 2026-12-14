import numpy as np
import matplotlib.pyplot as plt

# constants
L = 10
N = 100
h = L/N
iters = 1000

# initialise Dirichlet boundary conditions (dbcs)
Vini = np.zeros((N, N))
Vini[-1, :] = 100
Vini[0, :] = 0

# needle
Vini[:N//2, (N//2)-1:(N//2)+1] = 0


def laplace_nna(V, iters):

    for _ in range(iters):
        Vcurrent = V.copy()

        commonEdge = (Vcurrent[2:, 1:-1] + Vcurrent[:-2, 1:-1] + Vcurrent[1:-1, 2:] + Vcurrent[1:-1, :-2])
        commonVertex = (Vcurrent[2:, 2:] + Vcurrent[:-2, :-2] + Vcurrent[2:, :-2] + Vcurrent[:-2, 2:])

        V[1:-1, 1:-1] = (4 * commonEdge + commonVertex) / 20

        # side boundaries (Neumann)
        V[1:-1, 0] = V[1:-1, 1]
        V[1:-1, -1] = V[1:-1, -2]

        # reapply Dirichlet BCs
        V[-1, :] = 100
        V[0, :] = 0
        V[:N//2, (N//2)-1:(N//2)+1] = 0

        # convergence check
        if np.max(np.abs(V - Vcurrent)) < 1e-6:
            break

    return V



V_final = laplace_nna(Vini, iters)
dVy, dVx = np.gradient(V_final, h)
Ex = -dVx
Ey = -dVy

x = np.linspace(-L//2, L//2, N)
y = np.linspace(-L//2, L//2, N)

plt.figure(figsize=(6, 6))
plt.contourf(x, y, V_final, levels=600, cmap='cividis')
plt.colorbar(label='Potential $V$')
plt.plot([0, 0], [y[0], y[N//2]], color='cyan', linewidth=2, label='Needle (V=0)')
plt.xlabel('$x$'); plt.ylabel('$y$')
plt.title('Potential Distribution — Lightning Rod')
plt.legend(); plt.tight_layout()
plt.savefig('q3_potential.png', dpi=500)
plt.show()

step = 5
plt.figure(figsize=(6, 6))
plt.contourf(x, y, V_final, levels=50, cmap='hot', alpha=0.6)
plt.streamplot(x,y,Ex,Ey,color='white', density=1.5, linewidth=0.8, arrowsize=0.8)
plt.plot([0, 0], [y[0], y[N//2]], color='cyan', linewidth=2)
plt.xlabel('$x$'); plt.ylabel('$y$')
plt.title('Electric Field Vectors — Lightning Rod')
plt.tight_layout()
plt.savefig('q3_field.png', dpi=500)
plt.show()