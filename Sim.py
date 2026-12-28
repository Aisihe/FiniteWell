import numpy as np
from numba import njit, prange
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
            V = self.v[::stride, ::stride]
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
            self.v = V(self.x).astype(np.float32)
            psi = psi0(self.x).astype(np.complex64)
        elif dim == 2:
            self.v = V(self.x, self.y).astype(np.float32)
            psi = psi0(self.x, self.y).astype(np.complex64)
        elif dim == 3:
            self.v = V(self.x, self.y, self.z).astype(np.float32)
            psi = psi0(self.x, self.y, self.z).astype(np.complex64)

        psi = psi / np.sqrt(np.sum(np.abs(psi)**2) * self.da)
        self.p = psi

    # def momentum_space(self, psi=None):
    #     """phi(p) on grid p = hbar*k, normalized so sum|phi|^2 dp = 1."""
    #     psi = self.psi if psi is None else psi
    #     phi = np.fft.fft(psi) * self.dx / np.sqrt(2 * np.pi * self.hbar)
    #     return np.fft.fftshift(phi)


#break into real and complex part
#use np.float32
#solve system with rk4

    # def propagate(self, out, p, V, c, d):
    #     da = self.dx * self.dy
    #     N = self.N
    #     return _propagate(out, p, V, c, d, da, N)

    def solve(self, tf, dt):
        p = self.p
        vr = self.v
        da = self.dx * self.dy
        N = self.N
        a = self.hbar/(2 * self.m)
        b = 1 / self.hbar
        anim_length = self.anim_length
        stride = self.stride
        save_every = int(tf / (anim_length * dt))

        print(f"method utilizes {8 * N**2 * 4} bytes in cache and {8 * (N/stride)**2 * 4 * anim_length} bytes in storage")

        times, probs = _solve(tf, dt, p, vr, da, N, a, b, save_every, stride)
        self.times = np.asarray(times)
        self.probs = np.asarray(probs)

   
@njit
def _propagate2(pAp, pB, V, a, b, da, N):
    # dpsi/dt =  ihbar/2m lap(psi) - iV/hbar  psi
    for x in range(1, N-1):
        for y in range(1, N-1):
            ham = a * (pB[x+1, y] + pB[x,y+1] - 4 * pB[x,y] + pB[x-1,y] + pB[x,y-1]) / (da) + b * V[x,y] * pB[x,y]
            pAp[x,y] += 1j * ham
            
@njit
def rk4(p, V, a, b, N, da, dt, k1, k2, k3, k4):

    ham(k1, p,             V, a, b, N, da)
    ham(k2, p + k1 * dt/2, V, a, b, N, da)
    ham(k3, p + k2 * dt/2, V, a, b, N, da)
    ham(k4, p + k3 * dt  , V, a, b, N, da)
  
    p += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    
@njit(parallel=True)
def ham(k, p, V, a, b, N, da):
    for x in prange(1, N-1):
        for y in range(1, N-1):
            k[x,y] = 1j * (a * (p[x+1, y] + p[x,y+1] - 4 * p[x,y] + p[x-1,y] + p[x,y-1]) / (da) - b * V[x,y] * p[x,y])
  
@njit
def _solve(tf, dt, p0, vr, da, N, a, b, save_every : int, stride):
    """Returns (times, psi_array) with shape (n_saved, N)."""
    steps = int(round(tf / dt))
    n_saved = (max(steps - 1, 0) // save_every)
    times = np.empty(n_saved)
    ny, nx = p0[::stride, ::stride].shape
    probs = np.zeros((n_saved, ny, nx)).astype(np.float64)

    p = np.copy(p0)
    k1 = np.zeros_like(p)
    k2 = np.zeros_like(p)
    k3 = np.zeros_like(p)
    k4 = np.zeros_like(p)

    #rk4
    for t in range(steps):
        
        rk4(p, vr, a, b, N, da, dt, k1, k2, k3, k4)
        
        if t % save_every == 0:
            times[t//save_every-1] = (t+1)*dt
            probs[t//save_every-1] = np.abs(p)[::stride, ::stride]**2
    
    return times, probs
