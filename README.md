# Monte Carlo Probability Simulations

A computational exploration of classic probability problems using Monte Carlo methods — empirically verifying theoretical results through large-scale random sampling.

## Simulations

**1. Estimating π via Geometric Sampling**
Sample random (x, y) points in a unit square and compute what fraction falls inside the inscribed circle. Since Area_circle / Area_square = π/4, we get π ≈ 4 × (points inside) / (total points).

**2. Monty Hall Problem**
Simulate 30,000+ games of the classic game show puzzle. Empirically confirms that switching doors wins 2/3 of the time — not 1/2 as intuition suggests.

**3. Birthday Paradox**
For each group size k, simulate thousands of random groups and count shared-birthday collisions. Confirms the theoretical result: 50% probability at just k = 23 people.

**4. Symmetric Random Walks**
Simulate particles taking +1/-1 steps with equal probability. Demonstrates how the standard deviation of displacement grows as √n, forming the diffusion envelope.

**5. Buffon's Needle**
A second, independent method of estimating π by dropping virtual needles onto parallel lines. The crossing probability relates to π through the formula: P(cross) = 2L / (πD).

## Output

![Monte Carlo Results](monte_carlo_results.png)

## Run It

**Locally:**
```bash
python monte_carlo.py
```

**Google Colab:**
Open `Monte_Carlo_Simulations.ipynb` in [Google Colab](https://colab.research.google.com/) — no dependencies to install, everything runs with NumPy and matplotlib (pre-installed in Colab).

## Tools

Python, NumPy, matplotlib

## Author

Gage Fagan
