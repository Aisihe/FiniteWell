import numpy as np
from typing import Callable
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


class Sim:
    def __init__(self, psi0: Callable, V: Callable, x_min, x_max, y_min, y_max, N=2048,
                 hbar=1.0, m=1.0):
        """
        psi0: initial wavefunction in x-basis
        V   : potential
        x_min:Bounds of animation
        x_max:Bounds of animation
        N = how fine to integrate
        """
        self.hbar, self.m = hbar, m
        self.x = np.linspace(x_min, x_max, N, endpoint=False).reshape((N, 1))
        self.y = np.linspace(y_min, y_max, N, endpoint=False).reshape((1, N))
        self.dx = (x_max - x_min) / N
        self.dy = (y_max - y_min) / N

        self.V = V(self.x, self.y).astype(complex)
        self.psi = self._normalize(psi0(self.x, self.y).astype(complex))

    def _normalize(self, psi):
        return psi / np.sqrt(np.sum(np.abs(psi)**2) * self.dy * self.dx)

    def momentum_space(self, psi=None):
        """phi(p) on grid p = hbar*k, normalized so sum|phi|^2 dp = 1."""
        psi = self.psi if psi is None else psi
        phi = np.fft.fft(psi) * self.dx / np.sqrt(2 * np.pi * self.hbar)
        return np.fft.fftshift(phi)


#break into real and complex part
#use np.float32
#solve system with rk4
  
    def propagate(self, psi, V, dt):
        # dpsi/dt = -i/hbar * (P^2 / 2M  - V) psi
        hbar, m = self.hbar, self.m
        dx, dy = self.dx, self.dy
        grad = np.gradient(psi, (dx, dy))
        laplacian = np.gradient(grad[0], dx)[0] + np.gradient(grad[1], dy)[1]

        RHS = np.multiply(laplacian, hbar * 1j / (2 * m)) - np.multiply(V * psi, 1j / hbar) 

        return dt * RHS + psi
    
    def solve(self, tf, dt, save_every=50):
        #change this method to solve the PDE 
        #psi and V are stored as 2x2 matrices
        #represent d/di^2 (psi) through finite differences (or better approximations)
        #

        """Returns (times, psi_array) with shape (n_saved, N)."""
        psi = self.psi
        V = self.V
     
        steps = int(round(tf / dt))
        times, frames = [], []

        for t in range(steps):
            psi = self.propagate(psi, V, dt)
            psi = self._normalize(psi)

            if t % save_every == 0:
                times.append((t + 1) * dt)
                frames.append(psi.copy())
        
        return np.array(times), np.array(frames)

    def animate(self, sim, times, frames, dim, interval=30, show_potential=True):
        if dim == 1:
            x = sim.x
            prob = np.abs(frames)**2                      # |psi|^2, shape (n_frames, N)

            fig, ax = plt.subplots(figsize=(10, 5))
            line, = ax.plot(x, prob[0], color="C0", lw=1.5, label=r"$|\psi|^2$")
            ax.fill_between(x, 0, prob[0], alpha=0)       # placeholder so limits behave

            ymax = prob.max() * 1.1
            ax.set_xlim(x[0], x[-1])
            ax.set_ylim(0, ymax)
            ax.set_xlabel("x")
            ax.set_ylabel(r"$|\psi(x,t)|^2$")

            if show_potential:
                # Scale V to fit the plot, on a second axis so units don't clash
                ax2 = ax.twinx()
                ax2.plot(x, sim.Vx, color="C3", lw=1, alpha=0.6, label="V(x)")
                ax2.set_ylabel("V(x)", color="C3")
                ax2.set_ylim(min(sim.Vx.min(), 0), max(sim.Vx.max(), 1e-9) * 1.1)

            title = ax.set_title(f"t = {times[0]:.2f}")

            def update1(i):
                line.set_ydata(prob[i])
                title.set_text(f"t = {times[i]:.2f}")
                return line, title

            anim = FuncAnimation(fig, update1, frames=len(times),
                                interval=interval, blit=False)
            return anim
        elif dim == 2:
            x = sim.x
            y = sim.y
            V = sim.V
            prob = np.abs(frames) ** 2

            fig, ax = plt.subplots(figsize=(10, 5))
            im = ax.imshow(prob[0].T, origin="lower", 
                        extent=(x[0], x[-1], y[0], y[-1]),
                        cmap="viridis", aspect="equal")
            
            fig.colorbar(im, ax=ax, label="$|\psi|^2$")
            title = ax.set_title(f"t = {times[0]:.2f}")

            ax.contour(x, y, V, levels=8, color="white", alpha=0.7)

            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect("equal")

            def update2(i):
                im.set_data(prob[i])
                title.set_text(f"t = {times[i]:.2f}")
                return im, title

            anim = FuncAnimation(fig, update2, frames=len(times), interval=40)
            return anim
            
            

            