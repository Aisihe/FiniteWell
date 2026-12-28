import numpy as np
from numba import njit
from typing import Callable
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


class Sim:


    def animate(self, interval=30, show_potential=True):
        dim = self.dim
        stride = self.stride
        times = self.times
        probs = self.probs 

        if dim == 1:
            x = self.x[::stride]
            V = self.Vr[::stride]

            fig, ax = plt.subplots(figsize=(10, 5))
            line, = ax.plot(x, probs[0], color="C0", lw=1.5, label=r"$|\psi|^2$")
            ax.fill_between(x, 0, probs[0], alpha=0)       # placeholder so limits behave

            ymax = probs.max() * 1.1
            ax.set_xlim(x[0], x[-1])
            ax.set_ylim(0, ymax)
            ax.set_xlabel("x")
            ax.set_ylabel(r"$|\psi(x,t)|^2$")

            if show_potential:
                # Scale V to fit the plot, on a second axis so units don't clash
                ax2 = ax.twinx()
                ax2.plot(x, V, color="C3", lw=1, alpha=0.6, label="V(x)")
                ax2.set_ylabel("V(x)", color="C3")
                ax2.set_ylim(min(V.min(), 0), max(V.max(), 1e-9) * 1.1)

            title = ax.set_title(f"t = {times[0]:.2f}")

            def update1(i):
                line.set_ydata(probs[i])
                title.set_text(f"t = {times[i]:.2f}")
                return line, title

            anim = FuncAnimation(fig, update1, frames=len(times),
                                interval=interval, blit=False)
            return anim
            #def animate(self, times, probs, stride=4, interval=40, show_potential=True):
        elif dim == 2:
            x = self.x[::stride, ::stride]
            y = self.y[::stride, ::stride]
            V = self.Vr[::stride, ::stride]
            zmax = probs.max()

            fig = plt.figure(figsize=(7, 6))
            ax = fig.add_subplot(projection="3d")


            def draw(i):
                return ax.plot_surface(x, y, probs[i], cmap="viridis",
                    vmin=0, rcount=80, ccount=80, linewidth=0)

            psi = draw(0)

            if show_potential and V.min() != V.max():
                ax.contour(x, y, V, levels=8, colors="red", alpha=0.7)

            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel(r"$|\psi|^2$")
            ax.set_zlim(0, zmax)
            title = ax.set_title(f"t = {times[0]:.3f}")

            def update(i):
                nonlocal psi
                psi.remove()
                psi = draw(i)
                ax.set_title(f"t = {times[i]:.3f}")
                return psi,


            return FuncAnimation(fig, update, frames=len(times),
                                interval=interval, blit=False)
            
    def __init__(self, psi0: Callable, V: Callable, bounds, stride:int, anim_length=100, N=2048,
                 hbar=1.0, m=1.0):
        """
        psi0: initial wavefunction in x-basis
        V   : potential
        x_min:Bounds of animation
        x_max:Bounds of animation
        N = how fine to integrate
        """
        dim = len(bounds) // 2
        self.dim = dim
        if dim >= 1:
            x_min = bounds[0]
            x_max = bounds[1]
            self.x = np.linspace(x_min, x_max, N, endpoint=True)
            self.dx = (x_max - x_min) / N
            self.da = self.dx
            self.x = np.meshgrid(self.x, indexing='xy')
        if dim >= 2:
            y_min = bounds[2]
            y_max = bounds[3]
            self.y = np.linspace(y_min, y_max, N, endpoint=True)
            self.dy = (y_max - y_min) / N
            self.da *= self.dy
            self.x, self.y = np.meshgrid(self.x, self.y, indexing='xy')
        if dim >= 3: 
            z_min = bounds[4]
            z_max = bounds[5]
            self.z = np.linspace(y_min, y_max, N, endpoint=True)
            self.dz = (z_max - z_min) / N
            self.da *= self.dz
            self.x, self.y, self.z = np.meshgrid(self.x, self.y, self.z, indexing='xy')

        self.hbar, self.m = hbar, m
        self.N = N
        self.stride = stride
        self.anim_length = anim_length

        if dim == 1:
            complexPotential = V(self.x).astype(complex)
            psi = psi0(self.x).astype(complex)
        elif dim == 2:
            complexPotential = V(self.x, self.y).astype(complex)
            psi = psi0(self.x, self.y).astype(complex)
        elif dim == 3:
            complexPotential = V(self.x, self.y, self.z).astype(complex)
            psi = psi0(self.x, self.y, self.z).astype(complex)

        self.Vr = np.real(complexPotential).astype(np.float32)
        self.Vc = np.imag(complexPotential).astype(np.float32)

        psi = psi / np.sqrt(np.sum(np.abs(psi)**2) * self.da)
        self.pr = np.real(psi).astype(np.float32)
        self.pc = np.imag(psi).astype(np.float32)




    def momentum_space(self, psi=None):
        """phi(p) on grid p = hbar*k, normalized so sum|phi|^2 dp = 1."""
        psi = self.psi if psi is None else psi
        phi = np.fft.fft(psi) * self.dx / np.sqrt(2 * np.pi * self.hbar)
        return np.fft.fftshift(phi)


#break into real and complex part
#use np.float32
#solve system with rk4

    def propagate(self, out, p, V, c, d):
        da = self.dx * self.dy
        N = self.N
        return _propagate(out, p, V, c, d, da, N)

    def solve(self, tf, dt):
        pr, pc = self.pr, self.pc
        vr = self.Vr
        da = self.dx * self.dy
        N = self.N
        anim_length = self.anim_length
        stride = self.stride
        save_every = int(tf / (anim_length * dt))

        print("method utilizes {8 * N**2 * 4} bytes in cache and {8 * (N/stride)**2 * 4 * anim_length} bytes in storage")

        self.times, self.probs = _solve(tf, dt, pr, pc, vr, da, N, save_every, stride)

   
@njit
def _propagate2(pAp, pB, V, c, d, da, N):
    # dpsi/dt = -i/hbar * (P^2 / 2M  - V) psi
    for x in range(1, N-1):
        for y in range(1, N-1):
            ham = c * (pB[x+1, y] + pB[x,y+1] - 4 * pB[x,y] + pB[x-1,y] + pB[x,y-1]) / (da) + d * V[x,y] * pB[x,y])
            pAp[x,y] += ham
            
@njit
def _propagate4(pAppp, pApp, pBp, pA, V, c, d, da, N):
    # dpsi/dt = -i/hbar * (P^2 / 2M  - V) psi
    for x in range(1, N-1):
        for y in range(1, N-1):
            ham = c * (pBp[x+1, y] + pBp[x,y+1] - 4 * pBp[x,y] + pBp[x-1,y] + pBp[x,y-1]) / (da) + d * V[x,y] * pBp[x,y])
            p1ppp[x,y] += -8 * pApp - ham + 8 * pA
    

    

@njit
def _solve(tf, dt, pr0, pc0, vr, da, N, save_every : int, stride):
    #change this method to solve the PDE 
    #psi and V are stored as 2x2 matrices
    #represent d/di^2 (psi) through finite differences (or better approximations)
    #

    """Returns (times, psi_array) with shape (n_saved, N)."""
    tdt = 2 * dt
    a = 1 * tdt # self.hbar / 2 * self.m
    b = 1 * tdt# 1 / self.hbar
   

    steps = int(round(tf / dt))
    n_saved = (max(steps - 1, 0) // save_every)
    times = np.empty(n_saved)
    ny, nx = pr0[::stride, ::stride].shape
    probs = np.zeros((n_saved, ny, nx)).astype(np.float32)
    k = 0

    #first , forward euler, O(h)
    prppp = np.copy(pr0)
    prpp  = np.copy(prppp)

    pcppp = np.copy(pc0)
    pcpp  = np.copy(pcppp)

    #second third and fourth, central euler, O(h^2)
    _propagate2(prpp, pcppp, vr, -a/2, b/2, da, N)
    _propagate2(pcpp, pcppp, vr,  a/2,-b/2, da, N)

    prp = np.copy(prpp)
    pcp = np.copy(pcpp)
    
    _propagate(prp, pcpp, vr, -a, b, da, N)
    _propagate(pcp, prpp, vr, a, -b, da, N)

    pr = np.copy(prp)
    pc = np.copy(pcp)
    
    _propagate(pr, pcp, vr, -a, b, da, N)
    _propagate(pc, prp, vr, a, -b, da, N)

    #nth step, central euler, O(h^4)
    for t in range(3, steps, 1):
        _propagate(prppp, prpp,  pcp, pr, vr, -a, b, da, N)
        _propagate(pcppp, pcpp,  prp, pc, vr,  a,-b, da, N)
        
        prppp, prpp, prp, pr = prpp, prp, pr, prppp
        pcppp, pcpp, pcp, pc = pcpp, pcp, pc, pcppp

        if t % save_every == 0:
            times[k] = (t+1)*dt
            probs[k] = pr[::stride, ::stride]**2 + pc[::stride, ::stride]**2
            k += 1
    
    return times, probs
