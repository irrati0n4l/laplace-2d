import numpy as np
import matplotlib.pyplot as plt

#set constants
L = 5e-3
N = 120
h = L/N
Vhu = int(np.floor(N/6)) #V heigth upper plate from top
Vhl = int(np.floor(5*N/6)) #V height lower plate from top
iters = 3000

#set Dirichlet boundary conditions (dbcs)
Vini = np.zeros((N,N))
Vini[Vhu,1:-1] = -5; Vini[Vhl,1:-1] = 5

def laplace_nna_uniform(V, iters, Vhu, Vhl):

    for _ in range(iters):
        Vcurrent = V.copy()

        #common edged and common vertexed consideration as per 8 nearest neighbors
        commonEdge = (Vcurrent[2:, 1:-1] + Vcurrent[:-2, 1:-1] + Vcurrent[1:-1, 2:] + Vcurrent[1:-1, :-2]) 
        commonVertex = (Vcurrent[2:, 2:] + Vcurrent[:-2, :-2] + Vcurrent[2:, :-2] + Vcurrent[:-2, 2:])


        #edge neighbors get weight 4
        #diagonal neighbors get weight 1
        V[1:-1,1:-1] = (4*commonEdge + commonVertex)/20
    
        #reset the dbcs modfied by the algorithm 
        V[Vhu,1:-1] = -5; V[Vhl,1:-1] = 5
        V[0,:] = 0; V[-1,:] = 0; V[:,0] = 0; V[:,-1]=0

        if np.max(np.abs(V-Vcurrent)) < 1e-6:
            break
    
    return V



#processing/plotting
Vunif = laplace_nna_uniform(Vini , iters, Vhu, Vhl)

dVy, dVx = np.gradient(Vunif,h)
Ex= -dVx
Ey= -dVy

Emag = np.sqrt(Ex**2 + Ey**2)
E_0 = Emag[:, N//2]

x_mm = np.linspace(-2.5, 2.5, N)
y_mm = np.linspace(-2.5, 2.5, N)

#plot 1: Equipotential Contour Map
plt.figure(figsize=(6, 5))
cf = plt.contourf(x_mm, y_mm, Vunif, levels=75, cmap='RdBu_r')
cl = plt.contour(x_mm, y_mm, Vunif, levels=20, colors='black', linewidths=0.5)
plt.colorbar(cf, label='Electric Potential $V$ (Volts)')
plt.xlabel('$x$ (mm)')
plt.ylabel('$y$ (mm)')
plt.title('Equipotential Contour Map')
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig('q1_equipotential.png', dpi=500)
plt.show()

#plot 2: Electric Field Lines 
plt.figure(figsize=(6, 5))
plt.contourf(x_mm, y_mm, Vunif, levels=50, cmap='RdBu_r')
plt.streamplot(x_mm, y_mm, Ex, Ey, color='black', density=2, linewidth=0.8, arrowsize=0.8)
plt.xlabel('$x$ (mm)')
plt.ylabel('$y$ (mm)')
plt.title('Electric Field Lines')
plt.tight_layout()
plt.savefig('q1_field_lines.png', dpi=500)
plt.show()


#plot 3: |E| along x=0
plt.figure(figsize=(6, 5))
plt.plot(y_mm, E_0, color='brown', linewidth=2)
plt.axvline(x=-5/3, color='red', linestyle='--', label='Bottom Plate (-5V)')
plt.axvline(x=5/3, color='green', linestyle='--', label='Top Plate (+5V)')
plt.xlabel('$y$ (mm)')
plt.ylabel('$|E|$ (V/m)')
plt.title('Electric Field Magnitude along $x=0$')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('q1_E_magnitude_slice.png', dpi=500)
plt.show()