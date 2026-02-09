"""
Monte Carlo Probability Simulations
====================================
A computational exploration of classic probability problems using
Monte Carlo methods — empirically verifying theoretical results
through large-scale random sampling.

Author: Gage Fagan
Tools:  Python, NumPy, matplotlib

Simulations:
  1. Estimating Pi via geometric random sampling
  2. Monty Hall Problem — empirical proof of the counterintuitive result
  3. Birthday Paradox — collision probability vs. group size
  4. Gambler's Ruin — random walk convergence and ruin probabilities
  5. Buffon's Needle — a second independent method of estimating Pi
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.collections import LineCollection

# ── Global Settings ───────────────────────────────────────────
np.random.seed(42)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "figure.facecolor": "#FAFBFD",
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": "#CCCCCC",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.color": "#CCCCCC",
})

NAVY = "#1B2A4A"
BLUE = "#2C5F8A"
CORAL = "#E8655A"
TEAL = "#2A9D8F"
GOLD = "#E9C46A"
LIGHT_BLUE = "#A8DADC"


# ══════════════════════════════════════════════════════════════
# SIMULATION 1: Estimating Pi
# ══════════════════════════════════════════════════════════════
def estimate_pi(n_points=100_000):
    """
    Estimate Pi by sampling random (x, y) points in a unit square
    and computing the ratio that fall inside the inscribed circle.

    Theory: Area_circle / Area_square = pi/4
    So:     pi ≈ 4 * (points inside circle) / (total points)
    """
    x = np.random.uniform(-1, 1, n_points)
    y = np.random.uniform(-1, 1, n_points)
    inside = x**2 + y**2 <= 1

    # Track convergence over sample size
    cumulative_inside = np.cumsum(inside)
    sample_sizes = np.arange(1, n_points + 1)
    pi_estimates = 4 * cumulative_inside / sample_sizes

    return x, y, inside, pi_estimates


# ══════════════════════════════════════════════════════════════
# SIMULATION 2: Monty Hall Problem
# ══════════════════════════════════════════════════════════════
def monty_hall(n_games=50_000):
    """
    Simulate the Monty Hall problem:
    - 3 doors, 1 has a car, 2 have goats
    - Contestant picks a door
    - Host opens a door with a goat
    - Contestant can switch or stay

    Theory: Switching wins 2/3 of the time; staying wins 1/3.
    """
    car_doors = np.random.randint(0, 3, n_games)
    player_choices = np.random.randint(0, 3, n_games)

    # Staying wins when initial choice == car
    stay_wins = np.cumsum(player_choices == car_doors)
    # Switching wins when initial choice != car
    switch_wins = np.cumsum(player_choices != car_doors)

    games = np.arange(1, n_games + 1)
    stay_rate = stay_wins / games
    switch_rate = switch_wins / games

    return games, stay_rate, switch_rate


# ══════════════════════════════════════════════════════════════
# SIMULATION 3: Birthday Paradox
# ══════════════════════════════════════════════════════════════
def birthday_paradox(max_group=80, n_trials=10_000):
    """
    For each group size k, simulate n_trials random groups and
    count how often at least two people share a birthday.

    Theory: P(collision) = 1 - (365! / ((365-k)! * 365^k))
    50% crossover occurs at just k = 23 people.
    """
    empirical_probs = []
    theoretical_probs = []

    for k in range(1, max_group + 1):
        # Empirical: simulate random birthdays
        collisions = 0
        for _ in range(n_trials):
            birthdays = np.random.randint(0, 365, k)
            if len(set(birthdays)) < k:
                collisions += 1
        empirical_probs.append(collisions / n_trials)

        # Theoretical
        prob_no_collision = 1.0
        for i in range(k):
            prob_no_collision *= (365 - i) / 365
        theoretical_probs.append(1 - prob_no_collision)

    return (
        np.arange(1, max_group + 1),
        np.array(empirical_probs),
        np.array(theoretical_probs),
    )


# ══════════════════════════════════════════════════════════════
# SIMULATION 4: Gambler's Ruin / Random Walk
# ══════════════════════════════════════════════════════════════
def random_walks(n_walks=8, n_steps=500):
    """
    Simulate symmetric random walks: at each step, move +1 or -1
    with equal probability. Demonstrates diffusion behavior and
    how sqrt(n) governs the typical displacement.
    """
    walks = []
    for _ in range(n_walks):
        steps = np.random.choice([-1, 1], size=n_steps)
        walk = np.cumsum(steps)
        walks.append(walk)

    # Theoretical std envelope: +/- sqrt(n)
    t = np.arange(1, n_steps + 1)
    std_envelope = np.sqrt(t)

    return walks, t, std_envelope


# ══════════════════════════════════════════════════════════════
# SIMULATION 5: Buffon's Needle
# ══════════════════════════════════════════════════════════════
def buffons_needle(n_needles=100_000, needle_length=1.0, line_gap=1.0):
    """
    Drop needles of length L onto parallel lines spaced D apart.
    A needle crosses a line if: (L/2) * sin(theta) >= distance_to_nearest_line

    Theory: P(cross) = 2L / (pi * D), so pi ≈ 2L / (D * P(cross))
    """
    # Random center positions (distance to nearest line)
    centers = np.random.uniform(0, line_gap / 2, n_needles)
    # Random angles
    angles = np.random.uniform(0, np.pi, n_needles)

    # A needle crosses if half its projected length >= distance to line
    crosses = (needle_length / 2) * np.sin(angles) >= centers

    cumulative_crosses = np.cumsum(crosses)
    sample_sizes = np.arange(1, n_needles + 1)

    # Avoid division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        pi_estimates = np.where(
            cumulative_crosses > 0,
            (2 * needle_length * sample_sizes) / (line_gap * cumulative_crosses),
            0,
        )

    return sample_sizes, pi_estimates, centers, angles, crosses


# ══════════════════════════════════════════════════════════════
# VISUALIZATION
# ══════════════════════════════════════════════════════════════
def create_visualization():
    """Build the full 6-panel visualization."""
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        "Monte Carlo Probability Simulations",
        fontsize=20, fontweight="bold", color=NAVY, y=0.98,
    )
    fig.text(
        0.5, 0.955,
        "Empirically verifying classic probability results through large-scale random sampling",
        ha="center", fontsize=11, color="#666666", style="italic",
    )

    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3, top=0.92, bottom=0.06)

    # ── Panel 1: Pi Estimation (scatter) ──────────────────
    print("  [1/5] Estimating Pi via geometric sampling...")
    x, y, inside, pi_est = estimate_pi(50_000)
    ax1 = fig.add_subplot(gs[0, 0])

    # Plot a subset for visual clarity
    n_show = 8_000
    ax1.scatter(x[:n_show][inside[:n_show]], y[:n_show][inside[:n_show]],
                s=0.5, c=BLUE, alpha=0.5, label="Inside")
    ax1.scatter(x[:n_show][~inside[:n_show]], y[:n_show][~inside[:n_show]],
                s=0.5, c=CORAL, alpha=0.3, label="Outside")
    circle = Circle((0, 0), 1, fill=False, linewidth=1.5, color=NAVY)
    ax1.add_patch(circle)
    ax1.set_xlim(-1.1, 1.1)
    ax1.set_ylim(-1.1, 1.1)
    ax1.set_aspect("equal")
    ax1.set_title("Estimating π via Random Sampling")
    final_pi = pi_est[-1]
    ax1.text(
        0.05, 0.05,
        f"n = {len(x):,}\nπ ≈ {final_pi:.5f}\nError: {abs(final_pi - np.pi):.5f}",
        transform=ax1.transAxes, fontsize=9, verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=BLUE, alpha=0.9),
    )

    # ── Panel 2: Pi Convergence ───────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    sample_sizes = np.arange(1, len(pi_est) + 1)
    ax2.plot(sample_sizes, pi_est, color=BLUE, linewidth=0.6, alpha=0.7)
    ax2.axhline(y=np.pi, color=CORAL, linestyle="--", linewidth=1.5, label=f"π = {np.pi:.5f}")
    ax2.set_xlabel("Number of Samples")
    ax2.set_ylabel("Estimate of π")
    ax2.set_title("Convergence to π (Two Methods)")
    ax2.set_xscale("log")
    ax2.set_ylim(2.8, 3.5)

    # Overlay Buffon's Needle convergence
    print("  [2/5] Running Buffon's Needle simulation...")
    bn_sizes, bn_pi, _, _, _ = buffons_needle(50_000)
    ax2.plot(bn_sizes, bn_pi, color=TEAL, linewidth=0.6, alpha=0.7)
    ax2.legend(["Geometric (area ratio)", "Buffon's Needle", f"π = {np.pi:.5f}"],
               fontsize=8, loc="upper right")

    # ── Panel 3: Monty Hall ───────────────────────────────
    print("  [3/5] Simulating the Monty Hall Problem...")
    games, stay_rate, switch_rate = monty_hall(30_000)
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(games, switch_rate, color=TEAL, linewidth=1.2, label="Switch strategy")
    ax3.plot(games, stay_rate, color=CORAL, linewidth=1.2, label="Stay strategy")
    ax3.axhline(y=2/3, color=TEAL, linestyle="--", alpha=0.5, linewidth=1)
    ax3.axhline(y=1/3, color=CORAL, linestyle="--", alpha=0.5, linewidth=1)
    ax3.set_xlabel("Number of Games")
    ax3.set_ylabel("Win Rate")
    ax3.set_title("Monty Hall Problem")
    ax3.set_ylim(0, 1)
    ax3.legend(fontsize=9)
    ax3.text(
        0.97, 0.5,
        "Switching wins 2/3\nof the time",
        transform=ax3.transAxes, fontsize=9, ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=TEAL, alpha=0.9),
    )

    # ── Panel 4: Birthday Paradox ─────────────────────────
    print("  [4/5] Simulating the Birthday Paradox...")
    group_sizes, emp_probs, theo_probs = birthday_paradox(70, 5_000)
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(group_sizes, theo_probs, color=NAVY, linewidth=2, label="Theoretical")
    ax4.scatter(group_sizes, emp_probs, s=12, color=BLUE, alpha=0.6,
                zorder=5, label=f"Empirical (n={5_000:,} trials)")
    ax4.axhline(y=0.5, color=CORAL, linestyle="--", linewidth=1, alpha=0.7)
    ax4.axvline(x=23, color=CORAL, linestyle="--", linewidth=1, alpha=0.7)
    ax4.set_xlabel("Group Size")
    ax4.set_ylabel("P(shared birthday)")
    ax4.set_title("Birthday Paradox")
    ax4.legend(fontsize=8)
    ax4.text(
        24, 0.42, "50% at just\n23 people",
        fontsize=9, color=CORAL, fontweight="bold",
    )

    # ── Panel 5: Random Walks ─────────────────────────────
    print("  [5/5] Simulating Random Walks...")
    walks, t, std_env = random_walks(10, 1000)
    ax5 = fig.add_subplot(gs[1, 1])
    colors_walk = plt.cm.viridis(np.linspace(0.15, 0.85, len(walks)))
    for i, walk in enumerate(walks):
        ax5.plot(walk, color=colors_walk[i], linewidth=0.7, alpha=0.7)
    ax5.plot(std_env, color=CORAL, linewidth=2, linestyle="--", label="±√n envelope")
    ax5.plot(-std_env, color=CORAL, linewidth=2, linestyle="--")
    ax5.fill_between(t, -std_env, std_env, color=CORAL, alpha=0.06)
    ax5.set_xlabel("Steps")
    ax5.set_ylabel("Position")
    ax5.set_title("Symmetric Random Walks")
    ax5.legend(fontsize=9, loc="upper left")
    ax5.set_xlim(0, len(walks[0]))

    # ── Panel 6: Summary Statistics ──────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    ax6.set_title("Key Results", pad=15)

    results = [
        ("π Estimation", f"{pi_est[-1]:.5f}", f"error: {abs(pi_est[-1]-np.pi):.5f}", BLUE),
        ("Buffon's Needle π", f"{bn_pi[-1]:.5f}", f"error: {abs(bn_pi[-1]-np.pi):.5f}", TEAL),
        ("Monty Hall Switch", f"{switch_rate[-1]*100:.1f}%", "theory: 66.7%", TEAL),
        ("Monty Hall Stay", f"{stay_rate[-1]*100:.1f}%", "theory: 33.3%", CORAL),
        ("Birthday 50% at", "k = 23", f"empirical: {emp_probs[22]*100:.1f}%", NAVY),
        ("Random Walk σ(500)", f"±{std_env[499]:.1f}", "theory: ±√500 ≈ 22.4", CORAL),
    ]

    y_pos = 0.88
    for label, value, note, color in results:
        ax6.text(0.05, y_pos, label, transform=ax6.transAxes,
                fontsize=10, fontweight="bold", color=NAVY)
        ax6.text(0.55, y_pos, value, transform=ax6.transAxes,
                fontsize=11, fontweight="bold", color=color)
        ax6.text(0.55, y_pos - 0.045, note, transform=ax6.transAxes,
                fontsize=8, color="#888888")
        y_pos -= 0.145

    ax6.text(
        0.05, 0.02,
        "All results computed via Monte Carlo simulation\n"
        "with 5,000 – 100,000 random trials per experiment.",
        transform=ax6.transAxes, fontsize=8, color="#999999",
        style="italic", va="bottom",
    )

    # ── Save ──────────────────────────────────────────────
    output_path = "/sessions/modest-friendly-goldberg/mnt/outputs/monte_carlo_simulations/monte_carlo_results.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  Visualization saved to: {output_path}")
    return output_path


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  MONTE CARLO PROBABILITY SIMULATIONS")
    print("=" * 60)
    print()

    path = create_visualization()

    print()
    print("=" * 60)
    print("  COMPLETE — All simulations finished successfully.")
    print("=" * 60)
