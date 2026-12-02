import os

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14, "lines.linewidth": 2, "axes.titlesize": 16,
    # Okabe-Ito colorblind-safe palette
    "axes.prop_cycle": plt.cycler(color=["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]),
})


def gradient_descent(A, x0, h, steps):
    path = np.empty((steps+1, len(x0)))
    path[0] = x0
    for i in range(steps):
        path[i+1] = path[i] - h * (A @ path[i])
    return path


def heavy_ball(A, x0, h, beta, steps):
    path = np.empty((steps+1, len(x0)))
    path[0] = x0
    v = np.zeros(len(x0))
    for i in range(steps):
        v = beta * v - h * (A @ path[i])
        path[i+1] = path[i] + v
    return path


def gradient_flow(A, x0, ts):
    # A is symmetric, so x(t) = e^{-At} x0 = V e^{-Λt} V^T x0.
    w, V = np.linalg.eigh(A)
    return (np.exp(-np.outer(ts, w)) * (V.T @ x0)) @ V.T


def loss(A, path):
    return 0.5 * np.einsum("ki,ij,kj->k", path, A, path)


XLIM, YLIM = (-2.5, 4.5), (-2.5, 2.5)


def draw_bowl(ax, A):
    X, Y = np.meshgrid(np.linspace(*XLIM, 300), np.linspace(*YLIM, 300))
    L = 0.5 * (A[0, 0] * X**2 + 2 * A[0, 1] * X * Y + A[1, 1] * Y**2)
    # Levels evenly spaced in sqrt(L) so the ovals are evenly spaced, like a topo map.
    levels = np.linspace(0, np.sqrt(L.max()), 16)[1:] ** 2
    ax.contour(X, Y, L, levels=levels, colors="lightgray", linewidths=1)
    # Fixed limits so a diverging run leaves the frame instead of rescaling it.
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.plot(0, 0, "k*", markersize=12, zorder=5)


def draw_flow(ax, A, x0, t_end):
    flow = gradient_flow(A, x0, np.linspace(0, t_end, 300))
    ax.plot(flow[:, 0], flow[:, 1], "k--", linewidth=1.5, label="gradient flow")


def plot_lr_stability(A, x0, hs, steps):
    fig, axes = plt.subplots(1, len(hs), figsize=(5 * len(hs), 5))
    for ax, h in zip(axes, hs):
        draw_bowl(ax, A)
        draw_flow(ax, A, x0, steps * h)
        path = gradient_descent(A, x0, h, steps)
        # Stop drawing once a diverging run is well out of frame, or it smears into a solid block.
        path = path[np.all(np.abs(path) < 10, axis=1)]
        ax.plot(path[:, 0], path[:, 1], "o-", markersize=3, label="gradient descent")
        ax.set_title(f"h = {h}")
    axes[0].legend(loc="lower left", fontsize=11)
    fig.savefig("figures/lr_stability.png", dpi=200, bbox_inches="tight")


def plot_stiffness(bowls, x0, steps):
    fig, axes = plt.subplots(1, len(bowls), figsize=(5 * len(bowls), 5))
    for ax, lams in zip(axes, bowls):
        A = np.diag(lams)
        # Best fixed step for a quadratic: balances the slow and fast directions,
        # so the only difference between the two panels is the conditioning.
        h = round(2 / (min(lams) + max(lams)), 3)
        draw_bowl(ax, A)
        draw_flow(ax, A, x0, steps * h)
        path = gradient_descent(A, x0, h, steps)
        ax.plot(path[:, 0], path[:, 1], "o-", markersize=3, label="gradient descent")
        ax.set_title(f"λ = {lams[0]:g}, {lams[1]:g}   (h = {h})")
    axes[0].legend(loc="lower left", fontsize=11)
    fig.savefig("figures/stiffness.png", dpi=200, bbox_inches="tight")


def plot_momentum(A, x0, h, betas, steps):
    runs = {"gradient descent": gradient_descent(A, x0, h, steps)}
    for name, beta in betas.items():
        runs[f"{name} (β = {beta:.2f})"] = heavy_ball(A, x0, h, beta, steps)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, (name, path) in zip(axes.flat, runs.items()):
        draw_bowl(ax, A)
        ax.plot(path[:, 0], path[:, 1], "o-", markersize=3)
        ax.set_title(name)
    fig.savefig("figures/momentum_paths.png", dpi=200, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, path in runs.items():
        ax.semilogy(loss(A, path), label=name)
    ax.set_xlabel("iteration k")
    ax.set_ylabel("loss L(x_k)")
    ax.legend(fontsize=11)
    fig.savefig("figures/momentum_loss.png", dpi=200, bbox_inches="tight")


def plot_phase_portrait():
    # L = x^4/4 - x^2/2 + y^2/2: minima at (±1, 0), saddle at the origin.
    xs = np.linspace(-2, 2, 200)
    X, Y = np.meshgrid(xs, xs)
    U, V = X - X**3, -Y  # -∇L
    fig, ax = plt.subplots(figsize=(6, 6))
    # Direction field like the textbook's: unit-length arrows on a coarse grid.
    s = slice(None, None, 20)
    n = np.hypot(U[s, s], V[s, s]) + 1e-12
    ax.quiver(X[s, s], Y[s, s], U[s, s] / n, V[s, s] / n, color="lightgray", scale=30, width=0.004)
    # Whole solution curves from chosen starts; streamplot's default breaks them up to avoid crowding.
    edge = np.linspace(-1.8, 1.8, 7)
    starts = np.vstack([np.c_[edge, np.full(7, 1.95)], np.c_[edge, np.full(7, -1.95)],
                        [[-1.95, 0.8], [-1.95, -0.8], [1.95, 0.8], [1.95, -0.8], [0.02, 0], [-0.02, 0]]])
    ax.streamplot(X, Y, U, V, start_points=starts, broken_streamlines=False,
                  integration_direction="forward", color="dimgray", linewidth=1.3, arrowsize=1.3)
    ax.plot([-1, 1], [0, 0], "o", color="#009E73", markersize=12, label="minimum (stable node)")
    ax.plot(0, 0, "X", color="#D55E00", markersize=13, label="saddle")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=12)
    fig.savefig("figures/phase_portrait.png", dpi=200, bbox_inches="tight")


def animate_race(A, x0, h, beta, steps):
    from matplotlib.animation import FuncAnimation, PillowWriter

    gd = gradient_descent(A, x0, h, steps)
    hb = heavy_ball(A, x0, h, beta, steps)
    fig, ax = plt.subplots(figsize=(7, 4))
    draw_bowl(ax, A)
    gd_line, = ax.plot([], [], "o-", markersize=3, label="gradient descent")
    hb_line, = ax.plot([], [], "o-", markersize=3, label="momentum")
    ax.legend(loc="lower left", fontsize=11)

    def frame(k):
        gd_line.set_data(gd[:k+1, 0], gd[:k+1, 1])
        hb_line.set_data(hb[:k+1, 0], hb[:k+1, 1])
        return gd_line, hb_line

    anim = FuncAnimation(fig, frame, frames=steps + 1)
    anim.save("figures/race.gif", writer=PillowWriter(fps=8), dpi=100)


def check():
    A = np.array([[2.0]])
    h = 0.1
    path = gradient_descent(A, np.array([1.0]), h, 10)
    assert np.allclose(path[:, 0], (1 - h * 2) ** np.arange(11))
    assert abs(gradient_descent(A, np.array([1.0]), 0.9, 50)[-1, 0]) < 1e-3
    assert abs(gradient_descent(A, np.array([1.0]), 1.1, 50)[-1, 0]) > 1e3

    A = np.diag([1.0, 25.0])
    x0 = np.array([4.0, 2.0])
    assert np.allclose(heavy_ball(A, x0, 0.04, 0.0, 20), gradient_descent(A, x0, 0.04, 20))
    ts = np.linspace(0, 1, 5)
    assert np.allclose(gradient_flow(A, x0, ts), x0 * np.exp(-np.outer(ts, [1.0, 25.0])))

    R = np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]])
    tilted = R @ A @ R.T
    flow = gradient_flow(tilted, x0, [0.3])[0]
    assert np.allclose(flow, R @ (np.exp(-0.3 * np.array([1.0, 25.0])) * (R.T @ x0)))


if __name__ == "__main__":
    check()
    os.makedirs("figures", exist_ok=True)

    A = np.diag([1.0, 25.0])
    x0 = np.array([4.0, 2.0])
    plot_lr_stability(A, x0, [0.01, 0.075, 0.085], 30)
    plot_stiffness([[1.0, 2.0], [1.0, 25.0]], x0, 30)

    # Not 0.04: there h*λ_max = 1 exactly, so one step zeroes the steep direction and the zigzag disappears.
    h = 0.07
    beta_crit = (1 - np.sqrt(h * 1.0)) ** 2  # tuned to λ_min, the slow direction
    plot_momentum(A, x0, h, {"overdamped": 0.3, "critical": beta_crit, "underdamped": 0.9}, 60)
    plot_phase_portrait()
    animate_race(A, x0, h, beta_crit, 40)
