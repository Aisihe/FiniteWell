import numpy as np
from typing import Callable
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class Sim:
    def __init__(self, psi0: Callable, V: Callable, x_min, x_max, N=2048,
                 hbar=1.0, m=1.0):
        """
        psi0: initial wavefunction in x-basis
        V   : potential
        x_min:Bounds of animation
        x_max:Bounds of animation
        N = how fine to integrate
        """
        self.hbar, self.m = hbar, m
        self.x = np.linspace(x_min, x_max, N, endpoint=False)
        self.dx = self.x[1] - self.x[0]
        self.k = 2 * np.pi * np.fft.fftfreq(N, d=self.dx)   # wavenumbers
        self.Vx = V(self.x)
        self.psi = self._normalize(psi0(self.x).astype(complex))

    def _normalize(self, psi):
        return psi / np.sqrt(np.sum(np.abs(psi)**2) * self.dx)

    def momentum_space(self, psi=None):
        """phi(p) on grid p = hbar*k, normalized so sum|phi|^2 dp = 1."""
        psi = self.psi if psi is None else psi
        phi = np.fft.fft(psi) * self.dx / np.sqrt(2 * np.pi * self.hbar)
        p = self.hbar * self.k
        return np.fft.fftshift(p), np.fft.fftshift(phi)

    def solve(self, tf, dt, save_every=10):
        """Returns (times, psi_array) with shape (n_saved, N)."""
        hbar, m = self.hbar, self.m
        half_V = np.exp(-0.5j * self.Vx * dt / hbar)         # precomputed once
        kin = np.exp(-0.5j * hbar * self.k**2 * dt / m)

        steps = int(round(tf / dt))
        times, frames = [], []
        psi = self.psi
        for i in range(steps):
            psi = half_V * psi
            psi = np.fft.ifft(kin * np.fft.fft(psi))
            psi = half_V * psi
            if i % save_every == 0:
                times.append((i + 1) * dt)
                frames.append(psi.copy())
        self.psi = psi
        return np.array(times), np.array(frames)



    def animate(self, sim, times, frames, interval=30, show_potential=True):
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

        def update(i):
            line.set_ydata(prob[i])
            title.set_text(f"t = {times[i]:.2f}")
            return line, title

        anim = FuncAnimation(fig, update, frames=len(times),
                            interval=interval, blit=False)
        return anim
    