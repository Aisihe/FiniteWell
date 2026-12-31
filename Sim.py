import numpy as np
import scipy.fft as fft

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
            x = self.axes[0][::stride]
            V = self.v[::stride]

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
        elif dim == 2:
            x = self.axes[0][::stride, ::stride]
            y = self.axes[1][::stride, ::stride]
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
            
    def __init__(self, psi0: Callable, V: Callable, bounds, stride:int, typeS="d", N=2048,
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

        self.ds, self.axes, self.momenta = [], [], []
        self.typeS = typeS
        for i in range(0, len(bounds), 2):
            min = bounds[i]
            max = bounds[i+1]

            if(typeS == "d" or typeS == "c"):
                self.ds.append((max-min)/(N+1))
                self.axes.append(min + self.ds[-1] * np.arange(1, N + 1))   # walls excluded
                self.momenta.append(np.pi * np.arange(1, N + 1) / (max - min))
            elif (typeS == "f"):
                self.ds.append((max-min)/(N))
                self.momenta.append(2 * np.pi * fft.fftfreq(N, self.ds[-1]))
                self.axes.append(min + self.ds[-1] * np.arange(N))  
            



        self.axes = np.meshgrid(*self.axes, indexing='xy')
        self.momenta = sum(p**2 for p in np.meshgrid(*self.momenta, indexing='xy'))

        self.hbar, self.m = hbar, m
        self.N = N
        self.stride = stride

        self.v = V(*self.axes).astype(np.float32)
        psi = psi0(*self.axes).astype(np.complex64)
        psi = psi / np.sqrt(np.sum(np.abs(psi)**2) * np.prod(self.ds))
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

    def solve(self, tf, dt, save_every):
        p = self.p
        v = self.v
        p2 = self.momenta
        N = self.N
        hbar, m = self.hbar, self.m
        a = np.exp(-1j * v * dt / (2 * hbar))
        b = np.exp(-1j * hbar * dt * (p2) / (2 * m))

        stride = self.stride

        #print(f"method utilizes {8 * N**2 * 4} bytes in cache and {8 * (N/stride)**2 * 4 * anim_length} bytes in storage")

        times, probs = _solve(tf, dt, p, v, a, b, save_every, stride, self.typeS)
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

#@njit
def _splitstepD(p, a, b):
    #a = -1j * dt / 2 * hbar
    #b = -1j * dt / 2 * hbar * m
    p = multiplix(p, a)
    p = fft.idstn(multiplix(fft.dstn(p), b))
    p = multiplix(p, a)
    return p

def _splitstepC(p, a, b):
    #a = -1j * dt / 2 * hbar
    #b = -1j * dt / 2 * hbar * m
    p = a * p
    p = fft.idctn(b * fft.dctn(p, workers=-2), workers=-2)
    p = a * p
    return p

def _splitstepF(p, a, b):
    #a = -1j * dt / 2 * hbar
    #b = -1j * dt / 2 * hbar * m
    p = multiplix(p, a)
    p = fft.ifftn(multiplix(fft.fftn(p), b))
    p = multiplix(p, a)
    return p

@njit(parallel=True)
def multiplix(X, Y):
    x, y = X.shape
    for i in prange(x):
        for j in range(y):
            X[i, j] *= Y[i, j]
    return X


#@njit
def _solve(tf, dt, p0, v, a, b, save_every : int, stride, typeS):
    """Returns (times, psi_array) with shape (n_saved, N)."""
    steps = int(round(tf / dt))
    n_saved = (max(steps, 0) // save_every)
    sl = (slice(None, None, stride),) * p0.ndim

    times = np.empty(n_saved)
    probs = np.empty((n_saved, *p0[sl].shape))

    p = np.copy(p0)

    if(typeS == "d"):
        for t in range(steps):
            p = _splitstepD(p, a, b)
            if (((t + 1) % save_every == 0) or (t == 0)):
                i = (t+1) // save_every - 1
                times[i] = (t+1)*dt
                probs[i] = np.abs(p[sl])**2
    elif(typeS == "f"):
        for t in range(steps):
            p = _splitstepF(p, a, b)
            if (((t + 1) % save_every == 0) or (t == 0)):
                i = (t+1) // save_every - 1
                times[i] = (t+1)*dt
                probs[i] = np.abs(p[sl])**2
    elif(typeS == "c"):
        for t in range(steps):
            p = _splitstepC(p, a, b)
            if (((t + 1) % save_every == 0) or (t == 0)):
                i = (t+1) // save_every - 1
                times[i] = (t+1)*dt
                probs[i] = np.abs(p[sl])**2
    
    return times, probs
