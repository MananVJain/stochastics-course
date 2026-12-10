### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 9bb26475-95c0-5488-9c8b-34466f0a041f
# Packages
begin
	using PlutoUI, Random, Statistics, Markdown
end

# ╔═╡ ab240769-b91c-54a2-8dba-7994a0cfea86
md"""
# Tutorial 07: The Metropolis–Hastings Algorithm
*Stochastic Modeling and Simulation*\
Date: 10.12.2026

Colours: ``\textcolor{#4477AA}{\text{blue}}`` target ``\pi``, ``\textcolor{#EE7733}{\text{orange}}`` states of the chain, ``\textcolor{#AA3377}{\text{purple}}`` proposals, ``\textcolor{#228833}{\text{green}}`` acceptance probabilities, ``\textcolor{#CC3311}{\text{red}}`` rejections.
"""

# ╔═╡ 673da6c8-85d3-5826-bc69-c215e4d115ed
TableOfContents(title = "Contents", aside = true, depth = 2)

# ╔═╡ 37b6277b-c8cd-58fa-97a2-579b7e741a83
md"""
## 1. The problem

A geologist collects rock samples along the 3.6 km line from the Königstein across the Elbe valley to the Lilienstein (Figure 1). The number of samples taken near a position ``x`` should be proportional to the height ``f(x)`` of the ground above the Elbe at that position.

The geologist can determine ``f(x)`` at any single position, by measurement. He does not know the profile as a whole, and therefore not the normalising constant 

```math
C = \int_0^L f(x)\,dx.
```
The task is to generate sample positions from ``\pi`` using only point values of ``f``.
!!! tip "Problem"
    Generate samples ``\textcolor{#EE7733}{x_1}, \textcolor{#EE7733}{x_2}, \dots`` distributed according to

    ```math
    \textcolor{#4477AA}{\pi(x)} = \frac{f(x)}{C}, \qquad C = \int_0^L f(x)\,dx, \qquad L = 3.65 \text{ km},
    ```

    using only **point evaluations** of ``f``. The constant ``C`` is not known.

The histogram of the positions must reproduce the profile, and averages over the positions estimate expectations under ``\pi``. 
"""

# ╔═╡ 9b624ac1-38eb-5f75-92fb-cf1a20ad7431
md"""
!!! note "When to use Markov chain Monte Carlo"
    **What direct methods require.** Each of the earlier methods needs more than point values of the density:
    - the inverse transform needs the distribution function, and hence the constant ``C``;
    - accept–reject needs an envelope ``f \le M g`` with known ``M``, and its acceptance rate typically decays exponentially with the dimension;
    - the Gibbs sampler needs conditional distributions that can be sampled directly.

    **What MCMC requires.** Only ratios ``f(y)/f(x)`` of the unnormalised density at two points.

    **Use MCMC when**
    - the density is known only up to a constant,
    - the dimension is moderate to high, and
    - no direct sampler and no easily sampled conditional is available.

    This is the typical situation for posterior distributions in Bayesian statistics.

    **Avoid MCMC when**
    - a direct sampler exists,
    - the dimension is low enough for numerical integration to be cheap, or
    - independent samples are required: MCMC samples are correlated, and they follow ``\pi`` only after the chain has converged.
"""

# ╔═╡ 7d4b5c14-c466-5e86-8d98-eead47bb25ec
md"""
## 2. Strategies that fail

Four simple rules come to mind. B and D are random walks: from the current position ``x`` they propose ``y = x + \sigma\varepsilon``, where ``\varepsilon \sim \mathcal{N}(0, 1)`` is a standard normal random number and ``\sigma`` the step size (here 0.05 km).

- **A.** Draw positions uniformly on ``[0, L]``.
- **B.** Random walk; move to ``y`` only if ``f(y) > f(x)``.
- **C.** Draw uniformly; keep the position only if ``f(x) > 150`` m.
- **D.** Random walk; always move to ``y`` (if ``y \in [0, L]``).
"""

# ╔═╡ d31ae382-e679-5f89-9aa6-79d63b61e731
md"""
## 3. Why they fail

Strategies B and D are Markov chains, but ``\pi`` is not their stationary distribution: the balance equation ``\pi P = \pi`` (6.2) does not hold. A convenient sufficient condition for it is **detailed balance** (6.3),

```math
\pi(x)\,P(y \mid x) = \pi(y)\,P(x \mid y) \quad \text{for all } x, y,
```

which requires the probability flow from ``x`` to ``y`` to equal the flow from ``y`` to ``x``. The condition is sufficient but not necessary; its advantage is that it can be verified for one pair of states at a time.

The random walk of B and D generates a candidate ``y = x + \sigma\varepsilon`` with ``\varepsilon \sim \mathcal{N}(0, 1)``. The density of this candidate given ``x`` is the **proposal distribution**

```math
q(y \mid x) = \frac{1}{\sigma\sqrt{2\pi}}\, e^{-(y - x)^2 / 2\sigma^2},
```

which is symmetric, ``q(y \mid x) = q(x \mid y)``, and contains no information about ``\pi``. Both strategies violate detailed balance:
- in D every proposal is accepted, so ``P(y \mid x) = q(y \mid x)``, and the two flows ``\pi(x)\,q(y \mid x)`` and ``\pi(y)\,q(x \mid y)`` differ whenever ``\pi(x) \neq \pi(y)``;
- in B no downhill move is ever made, so the flow from high to low ground is zero.

Stationarity alone does not guarantee that the chain approaches ``\pi``. In addition, the chain must be **irreducible**, so that every region can be reached from every starting point, and **aperiodic**. Under these conditions time averages converge to expectations (Theorem 6.2):

```math
\frac1n \sum_{t=1}^{n} h(x_t) \;\longrightarrow\; E_\pi[h(X)] \qquad (n \to \infty).
```

**The task is therefore to keep the simple proposal ``q`` but to correct its moves, so that the chain satisfies detailed balance, is irreducible and aperiodic, and its states become samples from ``\pi``.**
"""

# ╔═╡ 3bcf4af3-0dc6-5bfe-8fc2-5c843fef15bb
md"""
## 4. Propose, then accept or reject

The construction separates two tasks. From the current state ``\textcolor{#EE7733}{x}``:

1. **propose** ``\textcolor{#AA3377}{y} \sim q(y \mid x)``, a distribution of our choice that is easy to sample;
2. **accept** with probability ``\textcolor{#228833}{\rho(y \mid x)}``; otherwise **stay** at ``\textcolor{#EE7733}{x}``.

For ``y \ne x`` the transition density is ``q(y \mid x)\,\rho(y \mid x)``. The proposal is normalised, ``\int q(y \mid x)\,dy = 1``, and carries no information about ``\pi``; the target enters only through ``\rho``, which is chosen so that detailed balance holds.

| Symbol | Meaning |
|:--|:--|
| ``\textcolor{#EE7733}{x}``, ``\textcolor{#EE7733}{x_k}`` | current state; state after ``k`` steps |
| ``\textcolor{#AA3377}{y}`` | proposed state |
| ``q(y \mid x)`` | proposal distribution |
| ``\textcolor{#228833}{\rho(y \mid x)}`` | acceptance probability |
| ``f = C\pi`` | unnormalised target |
| ``\varepsilon``, ``v`` | random numbers of one step: ``\varepsilon`` generates the proposal, ``v \sim \mathcal{U}(0, 1)`` decides |

One step therefore uses two random numbers in one dimension: ``\varepsilon`` and ``v``. In ``d`` dimensions the proposal ``y = x + \sigma\varepsilon`` needs ``d`` normal numbers, so one step uses ``d + 1``.
"""

# ╔═╡ 2905a07e-7275-5a1f-8da1-173d2115291b
md"""
## 5. The Metropolis algorithm

Metropolis, the Rosenbluths and the Tellers introduced the algorithm in 1953 at Los Alamos to simulate a system of interacting particles ([J. Chem. Phys. 21, 1087](https://doi.org/10.1063/1.1699114)). It was the first Markov chain Monte Carlo method.

They used a **symmetric** proposal, ``q(y \mid x) = q(x \mid y)``, such as the random walk ``\textcolor{#AA3377}{y} = \textcolor{#EE7733}{x} + \sigma\varepsilon``. Detailed balance then requires ``\pi(x)\,\rho(y \mid x) = \pi(y)\,\rho(x \mid y)``, which holds for

**(6.25)**
```math
\textcolor{#228833}{\rho(y \mid x)} = \min\Bigl\{1, \frac{\pi(y)}{\pi(x)}\Bigr\} = \min\Bigl\{1, \frac{f(y)}{f(x)}\Bigr\}.
```


- **The constant cancels:** ``\pi(y)/\pi(x) = f(y)/f(x)``.
- **Uphill moves are always accepted, downhill moves with probability ``f(y)/f(x)``.** Without downhill moves the chain only climbs (strategy B).
- **A rejection repeats the current state:** ``x_{k+1} = x_k`` is recorded. The repetitions give high positions their weight.

The decision uses ``v \sim \mathcal{U}(0, 1)``: accept if ``v < \rho``, which happens with probability ``\rho``.

In Figure 4 the selector ``k`` replaces ``f`` by ``kf``, a different unnormalised version of the same ``\pi``. The random numbers are fixed, so runs with different ``k`` can be compared step by step.
"""

# ╔═╡ 4a3794c9-d90e-55a3-a3c1-a2e86228cae3
md"""
The following implementation contains one error. Find and correct it; the check runs it on ``f(x) = e^{-x^2/2}``.
"""

# ╔═╡ 9147dcdf-525b-5375-9677-c74bf7eddef1
function metropolis(f, x0, σ, N)
	xs = Float64[]
	x = x0
	for k in 1:N
		y = x + σ * randn()                  # propose
		if rand() < min(1, f(y) / f(x))      # accept?
			x = y
			push!(xs, x)                     # record the state
		end
	end
	return xs
end

# ╔═╡ 782fcf69-d9cc-56f1-a6f1-0d5ee8d19de8
md"""
## 6. Non-symmetric proposals: the Hastings correction

The Metropolis rule (6.25) relies on a symmetric proposal, ``q(y \mid x) = q(x \mid y)``: proposing ``y`` from ``x`` is as likely as proposing ``x`` from ``y``. The random walk of Section 3 has this property, because its density depends only on the distance ``|y - x|``.

A proposal is **non-symmetric** if it favours some directions or regions, for example
- a random walk with drift, ``y = x + d + \sigma\varepsilon``, which prefers moves in the direction of ``d``;
- an **independent proposal** ``q(y \mid x) = g(y)``, which draws ``y`` from a fixed distribution ``g`` regardless of the current state, so that ``q(y \mid x) = g(y) \neq g(x) = q(x \mid y)`` in general.

Such a proposal offers some moves more often than their reverses. The rule (6.25) does not account for this, and the chain inherits the preference of ``q``.

**Example.** The geologist has an old, inaccurate map of the area. From it he guesses where the high ground is and turns this guess into a density ``g``: he expects 75 % of the high ground near the Königstein and 25 % near the Lilienstein (purple curve in Figure 5). Instead of a random step, he now draws each proposed position directly from this guess, ``y \sim g``. This is an independent proposal: ``y`` does not depend on where he currently stands.

**The correction.** For a general proposal, detailed balance requires (Eqs. 6.19, 6.20)

```math
\pi(x)\,q(y \mid x)\,\rho(y \mid x) = \pi(y)\,q(x \mid y)\,\rho(x \mid y).
```

Moves in the more frequent direction are thinned, and moves in the other direction are always accepted. This gives (6.21)

**(1)**
```math
\textcolor{#228833}{\rho(y \mid x)} = \min\Bigl\{1,\; \frac{f(y)}{f(x)}\,\frac{q(x \mid y)}{q(y \mid x)}\Bigr\}.
```

The factor ``q(x \mid y)/q(y \mid x)`` is the **Hastings correction** (W. K. Hastings, 1970, [Biometrika 57, 97](https://doi.org/10.1093/biomet/57.1.97)). For a symmetric proposal it equals 1, and (1) reduces to the Metropolis rule (6.25). For the map ``g``,

**(6.26)**
```math
\textcolor{#228833}{\rho(y \mid x)} = \min\Bigl\{1,\; \frac{f(y)\,g(x)}{f(x)\,g(y)}\Bigr\}.
```

"""

# ╔═╡ af5383d7-8433-5e05-9f13-1fa2bb8eafcd
md"""
The implementation below samples ``f(x) = e^{-x^2/2}`` with independent proposals from ``g = \mathcal{N}(0, 2^2)``. It contains one error.
"""

# ╔═╡ 8b2319fa-8d2d-5c68-ad8e-b06d79db9c6f
begin
	g_pdf(y) = exp(-y^2 / 8)                 # N(0, 2²), up to a constant

	function independent_mh(f, x0, N)
		xs = zeros(N)
		x = x0
		for k in 1:N
			y = 2 * randn()                      # propose from g, independent of x
			ρ = min(1, f(y) * g_pdf(y) / (f(x) * g_pdf(x)))
			if rand() < ρ
				x = y
			end
			xs[k] = x
		end
		return xs
	end
end

# ╔═╡ ab8df137-3b7b-508f-a710-c129ab4165a3
md"""
## 7. The Metropolis–Hastings algorithm

!!! tip "Algorithm 1 (Metropolis–Hastings)"
    Given an unnormalised target ``f = C\pi``, a proposal distribution ``q(y \mid x)`` and a start ``x_0``. For ``k = 0, 1, 2, \dots``:
    1. draw ``\textcolor{#AA3377}{y} \sim q(\cdot \mid \textcolor{#EE7733}{x_k})``;
    2. compute ``\textcolor{#228833}{\rho} = \min\Bigl\{1,\; \dfrac{f(\textcolor{#AA3377}{y})\,q(\textcolor{#EE7733}{x_k} \mid \textcolor{#AA3377}{y})}{f(\textcolor{#EE7733}{x_k})\,q(\textcolor{#AA3377}{y} \mid \textcolor{#EE7733}{x_k})}\Bigr\}``;
    3. draw ``v \sim \mathcal{U}(0, 1)``; if ``v < \textcolor{#228833}{\rho}`` set ``\textcolor{#EE7733}{x_{k+1}} = \textcolor{#AA3377}{y}``, otherwise ``\textcolor{#EE7733}{x_{k+1}} = \textcolor{#EE7733}{x_k}``.

    The chain satisfies detailed balance with respect to ``\pi``. It is irreducible if ``q(y \mid x) > 0`` for all ``x, y``, and aperiodic if ``\rho < 1`` with positive probability.

!!! note "Notes"
    **The kernel.** Sampling only from ``q`` and ``\mathcal{U}(0, 1)`` produces a chain with the transition kernel (Eqs. 6.22, 6.23)
    ```math
    P(x, y) = \rho(y \mid x)\,q(y \mid x) + \bigl(1 - a(x)\bigr)\,\delta(y - x), \qquad a(x) = \int \rho(y \mid x)\,q(y \mid x)\,dy,
    ```
    where ``1 - a(x)`` is the probability of staying.

    **Gibbs sampler.** With ``q(y \mid x) = \pi(y_i \mid x_{-i})`` and ``y_{-i} = x_{-i}`` the ratio in step 2 equals 1: the Gibbs sampler of Tutorial 06 is the special case in which every proposal is accepted.

Metropolis–Hastings is a standard tool across the sciences, for example in reconstructing evolutionary trees ([MrBayes](https://doi.org/10.1093/bioinformatics/btg180)) and in fitting astrophysical models ([emcee](https://arxiv.org/abs/1202.3665)).
"""

# ╔═╡ 75c9b638-b1f9-549e-9e98-24b177ff6cc9
md"""
## 8. A discrete example: Christmas markets along the Elbe

In December a visitor spends her evenings at the Christmas markets of five towns along the Elbe. She wants to visit each market in proportion to its size ``w_i``, the number of stalls, but she has no overview of all markets: each morning she learns only the size of her current market and of one proposed neighbour.

| ``i`` | 1 | 2 | 3 | 4 | 5 |
|:--|:--|:--|:--|:--|:--|
| market | Pirna | Stadt Wehlen | Kurort Rathen | Königstein | Bad Schandau |
| ``w_i`` (stalls) | 60 | 12 | 8 | 70 | 25 |

The stall numbers are illustrative. The target is ``\pi_i = w_i/\sum_j w_j``. 

- **Proposal:** a coin chooses the market downstream or upstream, ``q(i \pm 1 \mid i) = \tfrac12``. Beyond Pirna and Bad Schandau there is no market; that proposal is rejected.
- **Acceptance:** ``\rho(j \mid i) = \min\{1, w_j/w_i\}``.
"""

# ╔═╡ 254ecb47-7b1c-5f74-a754-580d2a8d206e
md"""
## 9. Tuning the proposal

The proposal q determines how fast the chain explores ``\pi``. For the random walk the step size ``\sigma`` sets a trade-off:

- ``\sigma`` small: almost every proposal is accepted, but the chain moves slowly and successive states are strongly correlated;
- ``\sigma`` large: most proposals land where ``f`` is small and are rejected; the chain stays in place for long stretches.
"""

# ╔═╡ 2c44e52c-1084-5cbd-bb01-dbc0f8fbd554
md"""
## 10. Bayesian inference: searching for a missing hiker

A hiker set off in the morning and has not returned by evening. The rescue team must decide where to send its only search team first. The unknown is the hiker's position ``\theta`` on the map, an area of ``4 \times 6`` km in the Saxon Switzerland National Park up to the Czech border, divided into 8 search sectors.

**What the team knows.**

1. **Prior** ``p(\theta)``. Lost hikers are usually found close to a trail and a few kilometres from where they were last seen. This gives every spot a score before any measurement.
2. **Likelihood** ``p(D \mid \theta)``. The phone network reports the distance ``\hat r`` between the phone and a mast, with an error of about 0.2 km, but not the direction. Spots at distance ``\hat r`` from the mast fit the report: on the map this is a ring.
3. **Posterior** ``p(\theta \mid D) \propto p(D \mid \theta)\,p(\theta)``. A spot is plausible only if it is near a trail *and* on the ring. The product is the **score** of the spot.

**Scores are not probabilities.** The score of a single spot is easy to compute. The scores tell us that one spot is, say, three times as plausible as another, but they do not sum to 1. To decide which sector to search, the team needs the probability of each sector: the sector's share of the total score. The total, the normalising constant ``p(D)``, is not available.

**Metropolis–Hastings answers the question by counting.** The chain moves over the map using only score ratios of two spots and visits each spot in proportion to its score. The fraction of time it spends in a sector estimates the probability of that sector.

**The search.** The team searches the most probable sector. If the hiker is there, the team finds her with probability 0.8. If not, this is new information: every score in that sector is multiplied by 0.2, the chain is run again, and the team moves on to the new most probable sector. This procedure is Bayesian search theory; it located the wreck of Air France flight 447 in 2011 ([Stone et al., 2014](https://arxiv.org/abs/1405.4720)).

On this small map the total score could still be summed cell by cell. A realistic search model has further unknowns (the time of the incident, the walking speed, whether the person is still moving), and that sum becomes infeasible.

Each *New scenario* draws a new place where the hiker was last seen, a new mast, a new reported distance and a hidden true position.
"""

# ╔═╡ 7fb98793-e127-54ae-9c11-bc473f74140d
md"""
**A simpler example.** Select *biased coin* in Figure 9.

*The question.* We toss a coin ``n`` times and observe ``k`` heads. Is the coin biased? The unknown is the probability ``\theta`` of heads; a fair coin has ``\theta = 0.5``.

*Prior.* Before tossing, we have no preference for any value: ``p(\theta) = 1`` on ``[0, 1]``.

*Likelihood.* If the probability of heads were ``\theta``, the probability of observing ``k`` heads in ``n`` tosses would be proportional to ``\theta^{k}(1 - \theta)^{n - k}``. It is large for values of ``\theta`` near ``k/n`` and small far from it.

*Posterior.* Prior × likelihood gives the score of each ``\theta``:

```math
p(\theta \mid D) \;\propto\; \theta^{k}(1 - \theta)^{n - k}.
```

*Metropolis–Hastings.* The chain moves over ``[0, 1]`` with random-walk proposals and accepts each move with ``\min\{1, \text{score}(\theta')/\text{score}(\theta)\}``. Its states are samples from the posterior. Averages over the chain answer the question: the posterior mean estimates ``\theta``, and the fraction of states with ``\theta > 0.5`` estimates ``P(\theta > 0.5 \mid D)``, the probability that the coin favours heads. If the central 95 % of the states (the 95 % credible interval) excludes ``0.5``, the coin is judged biased.

In the figure, choose ``n``, toss the coin, then run the chain. Each *New coin* has a hidden ``\theta``, fair or biased; *Reveal θ* shows it after the verdict. With few tosses the interval is wide and a bias is hard to detect; with more tosses it narrows.
"""

# ╔═╡ 5e6d04c7-a5bc-55f3-babe-3f6f21283216
md"""
## 11. What goes wrong

Each case below combines a target, a proposal and possibly an error. Read the setting and the proposal density (purple) in the figure, predict the outcome, then run.
"""

# ╔═╡ 36738b32-0866-53bc-ad52-35c3667ef17d
md"""
## Summary

| | |
|:--|:--|
| Problem | sample ``\pi = f/C`` from point evaluations of ``f``; ``C`` unknown |
| Idea | a Markov chain whose stationary distribution is ``\pi``, constructed via detailed balance |
| Algorithm | propose ``y \sim q(\cdot \mid x)``; accept with ``\rho = \min\{1, \frac{f(y)q(x \mid y)}{f(x)q(y \mid x)}\}``; otherwise repeat ``x`` |
| Proposals | random walk: ``\rho = \min\{1, f(y)/f(x)\}``; independent: ``\rho = \min\{1, \frac{f(y)g(x)}{f(x)g(y)}\}`` |
| Convergence | irreducible and aperiodic; time averages converge to expectations |
| Practice | step size and proposal determine efficiency; samples are correlated |
| Bayes | posterior ``\propto`` likelihood × prior; the normalising constant is not needed |

## Practice questions
"""

# ╔═╡ cb2b3958-cf5d-51cf-aabf-c73775dbf08d
md"""
## Further reading

- C. Feng, *The Markov-chain Monte Carlo interactive gallery*: <https://chi-feng.github.io/mcmc-demo/>
- D. W. Hogg and D. Foreman-Mackey, *Data analysis recipes: Using Markov chain Monte Carlo* (2018): <https://arxiv.org/abs/1710.06068>
- R. McElreath, *Statistical Rethinking*, 2nd ed., CRC Press, 2020, Chapter 9.
- L. Lin and M. A. Goodrich, *A Bayesian approach to modeling lost person behaviors* (2010): <https://doi.org/10.1007/s10588-010-9066-2>

## References

- I. F. Sbalzarini and C. Zechner, *Stochastic Modeling and Simulation*, lecture notes, TU Dresden, Section 6.2.
- N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller and E. Teller, *Equation of state calculations by fast computing machines*, J. Chem. Phys. 21, 1087–1092 (1953).
- W. K. Hastings, *Monte Carlo sampling methods using Markov chains and their applications*, Biometrika 57, 97–109 (1970).
- G. O. Roberts, A. Gelman and W. R. Gilks, *Weak convergence and optimal scaling of random walk Metropolis algorithms*, Ann. Appl. Probab. 7, 110–120 (1997).

**Data.** Elevation: Geodaten Sachsen (GeoSN), DGM1, Datenlizenz Deutschland – Namensnennung 2.0. Trails: © OpenStreetMap contributors (ODbL).
"""

# ╔═╡ 4847e9c5-e788-5b69-b965-eff0395f5f96
# Page style: figures, animated figures, questions and pseudocode
html"""<style>
.fg{margin:10px 0 6px}
.fg svg.fig{display:block;max-width:100%;height:auto;background:#fff}
.fg-cap{font-size:.9rem;color:#333;line-height:1.4;margin:6px 2px 0;max-width:720px}
.fg-cap p{margin:0}
.mcw{border:1px solid #e3e3df;border-radius:4px;padding:8px 8px 6px;background:#fff;margin:10px 0}
.mc-row{display:flex;flex-wrap:wrap;gap:4px;align-items:flex-start}
.mc-row canvas{display:block}
.mc-bar{display:flex;gap:10px 14px;align-items:center;flex-wrap:wrap;margin:4px 0 6px;font:13px system-ui,sans-serif;color:#333}
.mc-bar button{font:inherit;padding:3px 12px;border:1px solid #cfcfca;border-radius:3px;background:#fafaf8;cursor:pointer}
.mc-bar button.mc-play{min-width:84px;border-color:#4477AA;color:#2a4a6e}
.mc-bar select{font:inherit;padding:1px 4px;max-width:330px}
.mc-bar input[type=range]{vertical-align:middle;accent-color:#4477AA}
.mc-tabs{display:flex;gap:0;margin:0 0 6px;font:13px system-ui,sans-serif}
.mc-tabs button{font:inherit;padding:5px 14px;border:1px solid #cfcfca;background:#fafaf8;cursor:pointer;margin-right:-1px}
.mc-tabs button.on{background:#4477AA;border-color:#4477AA;color:#fff}
.mc-form{width:204px;font:12.5px/1.55 system-ui,sans-serif;color:#333;padding:2px 6px 4px;box-sizing:border-box}
.mc-keys{display:flex;flex-wrap:wrap;gap:4px 18px;font:12.5px system-ui,sans-serif;color:#333;margin:2px 0 6px 10px}
.mc-key{display:inline-flex;align-items:center;gap:6px}
.mc-key-line{display:inline-block;width:22px;border-top:2.5px solid}
.mc-key-band{display:inline-block;width:22px;height:10px}
.mc-key-dot{display:inline-block;width:8px;height:8px;border-radius:50%}
.mc-side{width:322px;box-sizing:border-box;border:1px solid #e6e6e1;border-radius:4px;padding:6px 2px 2px}
.mc-side-h{font:600 12.5px system-ui,sans-serif;padding:0 6px 4px;min-height:2.6em}
.mc-log{font:12px/1.5 ui-monospace,Menlo,Consolas,monospace;color:#333;padding:0 8px;height:92px;overflow:hidden}
.mc-read{font:13.5px/1.5 system-ui,sans-serif;color:#333;min-height:2.9em;margin-top:2px}
.mc-read div{margin:1px 0}
.mc-x{font:12.5px ui-monospace,Menlo,Consolas,monospace;letter-spacing:.02em}
.quiz{border:1px solid #e3e3df;border-radius:4px;padding:10px 14px;margin:14px 0;background:#fdfdfc}
.quiz-head{font-size:.74rem;letter-spacing:.09em;text-transform:uppercase;font-weight:700;color:#AA3377;margin-bottom:4px}
.quiz-q p{margin:2px 0 6px}
.quiz-opt{display:flex;gap:10px;align-items:baseline;border:1px solid #e3e3df;border-radius:4px;padding:5px 10px;margin:6px 0;cursor:pointer;background:#fff}
.quiz-opt:hover{border-color:#4477AA}
.quiz-opt p,.quiz-fb p{margin:0}
.quiz-key{font-weight:700;color:#8c8c8c;min-width:1.2em}
.quiz-opt.right{border-color:#228833;background:#eef6f0}
.quiz-opt.wrong{border-color:#CC3311;background:#fbf1ee}
.quiz-fb{border-radius:3px;padding:7px 12px;margin:6px 0 2px;font-size:.95rem}
.quiz-fb.yes{background:#eef6f0;border-left:3px solid #228833}
.quiz-fb.no{background:#fbf1ee;border-left:3px solid #CC3311}
.quiz-num input{font:inherit;padding:3px 8px;border:1px solid #cfcfca;border-radius:3px}
.quiz-num button{padding:2px 10px;cursor:pointer}
.pc{font:12.5px/1.6 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:#fafaf7;border:1px solid #e0e0da;border-radius:4px;padding:6px 0;min-width:300px;max-width:470px;color:#1b1b1b}
.pc-head{font:700 .72rem system-ui,sans-serif;letter-spacing:.09em;text-transform:uppercase;color:#3d4a5c;padding:0 10px 4px}
.pc-ln{position:relative;padding:0 10px 0 34px;white-space:pre}
.pc-no{position:absolute;left:8px;color:#a0a09a;z-index:1}
.pc-ln code{position:relative;z-index:1;font:inherit;background:none;padding:0}
.mc-col{display:flex;flex-direction:column;gap:4px;width:322px}
.mc-col canvas{display:block}
.mc-eq{font:14px/1.6 "Latin Modern Math","STIX Two Math","Cambria Math",Georgia,serif;color:#222;margin:4px 4px 2px;padding:5px 10px;background:#f7f7f4;border-left:3px solid #AA3377}
.pc.pc-fig{min-width:0;max-width:none;width:322px;box-sizing:border-box;font-size:11px;line-height:1.5;padding:5px 0}
.pc-ln.pc-on{background:#fde9d6}
.pc.pc-wide{max-width:660px;width:660px;box-sizing:border-box;margin:6px auto 0;font-size:12px}
.pc-val{margin-left:14px;font-family:system-ui,sans-serif;font-size:12px;color:#444}
.pc-ln.pc-on .pc-no{color:#EE7733;font-weight:700}
.pc-ln code sub{font-size:.75em}
.fill{border:1px solid #e3e3df;border-radius:4px;padding:10px 14px;margin:14px 0;background:#fdfdfc}
.fill .pc{max-width:none}
.fill select{font:inherit;font-size:.95em;padding:0 2px;border:1px solid #b9b9b3;border-radius:3px;background:#fffbe9}
.fill select.right{border-color:#228833;background:#eef6f0}
.fill select.wrong{border-color:#CC3311;background:#fbf1ee}
.fill-list{margin:4px 0;padding-left:1.4em;line-height:1.9}
.fill-bar{margin-top:8px;display:flex;gap:10px;align-items:center;font-size:.92rem}
.fill-bar button{padding:2px 10px;cursor:pointer}
.mc-log2{font:12.5px/1.5 system-ui,sans-serif;color:#222;background:#fafaf7;border:1px solid #e0e0da;border-left:3px solid #EE7733;border-radius:3px;padding:4px 8px;min-height:2.9em}
.mc-log2 sub{font-size:.75em}
.mc-hint{color:#777;font-size:12.5px}
.tf-row{display:grid;grid-template-columns:1fr auto;gap:2px 12px;align-items:center;border:1px solid #e3e3df;border-radius:4px;padding:5px 10px;margin:6px 0;background:#fff}
.tf-row p{margin:0}
.tf-b button{padding:1px 10px;margin-left:4px;cursor:pointer}
.tf-fb{grid-column:1/3;font-size:.93rem;color:#333;padding:3px 0 1px}
.tf-fb::before{content:attr(data-v) " ";font-weight:700}
.tf-row.right{border-color:#228833;background:#eef6f0}
.tf-row.wrong{border-color:#CC3311;background:#fbf1ee}
.gal{margin:6px 0 2px}
.gal-row{display:grid;grid-template-columns:1fr 110px;gap:2px 10px;align-items:center;border:1px solid #e3e3df;border-radius:4px;padding:4px 10px;margin:4px 0;font:13px system-ui,sans-serif}
.gal-row select{font:inherit}
.gal-why{grid-column:1/3;font-size:12.5px;color:#333}
.gal-why::before{content:"answer: " attr(data-v) " · ";font-weight:700}
.gal-row.right{border-color:#228833;background:#eef6f0}
.gal-row.wrong{border-color:#CC3311;background:#fbf1ee}
.mc-col3{display:flex;flex-direction:column;width:158px;gap:2px}
.mc-head3{font:700 12px system-ui,sans-serif}
.mc-log3{font:11.5px/1.45 system-ui,sans-serif;color:#222;min-height:4.4em}
.mc-log3 sub{font-size:.75em}
.mc-in-text{font:13px ui-monospace,Menlo,monospace;padding:2px 6px}
.mc-read sub,.mc-eq sub{font-size:.75em}
.mc-row{justify-content:center}
.kt{border-collapse:collapse;font:12.5px system-ui,sans-serif;margin:4px 0}
.kt th,.kt td{border:1px solid #e3e3df;padding:2px 8px;text-align:right}
.kt th{background:#f7f7f4;font-weight:600}
.kt-wrap{display:flex;flex-wrap:wrap;gap:6px 18px;margin:6px 0;font:12.5px system-ui,sans-serif}
.flow svg{display:block;max-width:100%;height:auto}
.pluto-docs-binding{display:none}
pluto-output table td,pluto-output table th{font-family:inherit !important;font-size:.95rem}
</style>"""

# ╔═╡ e4dddcd0-fbf8-58c6-9ffa-c642b7b38589
# Display helpers
begin
	tohtml(x) = sprint(show, MIME"text/html"(), x)    # the HTML of any displayable value
	xesc(s) = replace(string(s), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
	fmt(x::Real; d = 3) = string(round(x, sigdigits = d))
end;

# ╔═╡ 8b371d0f-c011-58e3-bbab-741346b96d76
# Interactive figures and pseudocode: the drawing code (MCJS, below) runs in the browser, so every run uses new random numbers
begin
	struct Widget
		kind::String                                # name of the figure in MCJS
		caption::Markdown.MD
		cases::Vector{Pair{String, Markdown.MD}}    # captions shown only for the selected case
	end
	widget(kind; caption = md"", cases = Pair{String, Markdown.MD}[]) = Widget(kind, caption, cases)
	function Base.show(io::IO, ::MIME"text/html", w::Widget)
		caps = join(("<div class=\"fg-cap\" data-case=\"$(k)\"$(i == 1 ? "" : " style=\"display:none\"")>$(tohtml(m))</div>" for (i, (k, m)) in enumerate(w.cases)))
		print(io, """<div class="mcw"><div class="mc-in"></div>$(isempty(w.cases) ? "<div class=\"fg-cap\">$(tohtml(w.caption))</div>" : caps)
		<script>
		const wrap = currentScript.parentElement, root = wrap.querySelector(".mc-in");
		const setCase = k => wrap.querySelectorAll(":scope > [data-case]").forEach(e => (e.style.display = e.dataset.case === k ? "" : "none"));
		for (let i = 0; !window.MC && i < 200; i++) await new Promise(r => setTimeout(r, 50));
		window.MC.$(w.kind)(root, { setCase }, invalidation);
		</script></div>""")
	end
	mc_library() = HTML("<script>" * MCJS * "</script>")

	# pseudocode with numbered lines
	pseudo(lines; title = "") = HTML("<div class=\"pc\">" * (title == "" ? "" : "<div class=\"pc-head\">$(xesc(title))</div>") *
		join("<div class=\"pc-ln\"><span class=\"pc-no\">$(i)</span><code>$(xesc(l))</code></div>" for (i, l) in enumerate(lines)) * "</div>")

	const MCJS = raw"""
window.MC = (() => {
'use strict';

// ---------- colours, numbers, random numbers ----------
const C = { blue: '#4477AA', orange: '#EE7733', red: '#CC3311', green: '#228833', purple: '#AA3377', ink: '#222' };
const GREY = '#8a8a8a', TEAL = '#009988';
const FONT = 'system-ui,-apple-system,"Segoe UI",Roboto,sans-serif';
const sup = e => String(e).replace(/./g, c => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.indexOf(c)]);
const sep = n => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ' ');   // 20000 → "20 000"
function fmt(x, d = 4) {   // short number, scientific notation for very small or large values
	if (!isFinite(x)) return '–';
	if (x === 0) return '0';
	const e = Math.floor(Math.log10(Math.abs(x)));
	return e < -3 || e > 5 ? (x / 10 ** e).toFixed(Math.max(d - 2, 1)) + ' × 10' + sup(e) : String(+x.toPrecision(d));
}
const U = Math.random;
function gauss() { let u = 0; while (u === 0) u = U(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * U()); }
const record = (n, N) => n < 300 || n % Math.ceil(n / 300) === 0 || n === N;   // keep about 300 points of a running estimate

// ---------- page elements ----------
function h(tag, attrs = {}, ...kids) {
	const e = document.createElement(tag);
	for (const [k, v] of Object.entries(attrs)) k.startsWith('on') ? (e[k] = v) : e.setAttribute(k, v);
	e.append(...kids);
	return e;
}
const button = (label, onclick, cls = '') => h('button', { class: cls, onclick }, label);
const bar = (...kids) => h('div', { class: 'mc-bar' }, ...kids);
const row = (...cvs) => h('div', { class: 'mc-row' }, ...cvs.map(c => c.c));
function select(label, options, value, onchange) {
	const s = h('select', {}, ...options.map(([v, t]) => h('option', { value: v }, t)));
	s.value = value; s.onchange = () => onchange(s.value);
	return h('label', {}, label + ' ', s);
}
function slider(label, min, max, stp, value, oninput, show = v => v) {
	const s = h('input', { type: 'range', min, max, step: stp, value }), b = h('b', {}, show(+value));
	s.oninput = () => { b.textContent = show(+s.value); oninput(+s.value); };
	return h('label', {}, label + ' ', s, ' ', b);
}
const col = (c, s) => `<span style="color:${c}">${s}</span>`;
// HTML in which "_x" and "_{..}" are written as subscripts
const sub = s => s.replace(/_\{([^}]*)\}|_([^\s<,.;:()]+)/g, (m, a, b) => `<sub>${a || b}</sub>`);
const say = (el, html) => { el.innerHTML = sub(html); };

// ---------- canvas drawing ----------
function canvas(w, ht) {   // a sharp canvas of w × ht CSS pixels
	const c = document.createElement('canvas'), d = Math.min(window.devicePixelRatio || 1, 3);
	c.width = Math.round(w * d); c.height = Math.round(ht * d); c.style.width = w + 'px'; c.style.height = ht + 'px';
	const x = c.getContext('2d'); x.setTransform(d, 0, 0, d, 0, 0);
	return { c, x, w, h: ht, d };
}
function clearCv(cv) { const x = cv.x; x.save(); x.setTransform(cv.d, 0, 0, cv.d, 0, 0); x.fillStyle = '#fff'; x.fillRect(0, 0, cv.w, cv.h); x.restore(); }
function dotAt(x, px, py, r, c) { x.fillStyle = c; x.beginPath(); x.arc(px, py, r, 0, 7); x.fill(); }
function crossAt(x, X, Y, r, c) { x.strokeStyle = c; x.lineWidth = 1.2; x.beginPath(); x.moveTo(X - r, Y - r); x.lineTo(X + r, Y + r); x.moveTo(X + r, Y - r); x.lineTo(X - r, Y + r); x.stroke(); }
// canvas text in which "_x" and "_{..}" are drawn as subscripts
function rich(x, s, X, Y, size, weight, align, draw) {
	const parts = [], re = /_\{([^}]*)\}|_(\S)/g; let m, last = 0; s = String(s);
	while ((m = re.exec(s))) { if (m.index > last) parts.push([s.slice(last, m.index), 0]); parts.push([m[1] || m[2], 1]); last = re.lastIndex; }
	if (last < s.length) parts.push([s.slice(last), 0]);
	const font = k => `${weight} ${k ? size * 0.72 : size}px ${FONT}`;
	let W = 0; parts.forEach(([t, k]) => { x.font = font(k); W += x.measureText(t).width; });
	let px = align === 'center' ? X - W / 2 : align === 'right' ? X - W : X;
	x.textAlign = 'left';
	parts.forEach(([t, k]) => { x.font = font(k); draw(t, px, k ? Y + size * 0.3 : Y); px += x.measureText(t).width; });
}
const text = (x, s, X, Y, c = C.ink, size = 13, weight = 400, align = 'left') => {
	x.fillStyle = c; x.textBaseline = 'middle'; rich(x, s, X, Y, size, weight, align, (t, a, b) => x.fillText(t, a, b));
};
const haloText = (x, s, X, Y, c, size = 13, weight = 600, align = 'left') => {   // with a white outline, readable on a map
	x.textBaseline = 'middle'; x.lineWidth = 4; x.strokeStyle = 'rgba(255,255,255,0.92)'; x.fillStyle = c;
	rich(x, s, X, Y, size, weight, align, (t, a, b) => { x.strokeText(t, a, b); x.fillText(t, a, b); });
};

// ---------- plots with axes ----------
function nice(a, b, n) {   // about n round tick values between a and b
	const p = 10 ** Math.floor(Math.log10((b - a) / n)), step = [1, 2, 2.5, 5, 10].map(m => m * p).find(s => (b - a) / s <= n + 0.5), out = [];
	for (let t = Math.ceil(a / step - 1e-9) * step; t <= b + 1e-9 * step; t += step) out.push(+t.toPrecision(10));
	return out;
}
function logticks([a, b]) { const out = []; for (let k = Math.ceil(Math.log10(a) - 1e-9); k <= Math.log10(b) + 1e-9; k++) out.push(10 ** k); return out; }
const ticklabel = (t, log) => { const k = Math.round(Math.log10(t)); return log && (k < -2 || k > 3) ? '10' + sup(k) : String(+t.toPrecision(log ? 3 : 6)); };
class Plot {
	constructor(cv, o) { Object.assign(this, { l: 56, r: 14, t: 30, b: 44, xlog: false, ylog: false, xlabel: '', ylabel: '', xticks: null, yticks: null }, o); this.cv = cv; this.x = cv.x; }
	get W() { return this.cv.w - this.l - this.r; }
	get H() { return this.cv.h - this.t - this.b; }
	X(v) { const f = this.xlog ? Math.log10 : z => z, a = f(this.xr[0]); return this.l + (f(v) - a) / (f(this.xr[1]) - a) * this.W; }
	Y(v) { const f = this.ylog ? Math.log10 : z => z, a = f(this.yr[0]); return this.t + this.H - (f(v) - a) / (f(this.yr[1]) - a) * this.H; }
	axes() {
		const x = this.x, l = this.l, t = this.t, W = this.W, H = this.H;
		x.strokeStyle = '#333'; x.lineWidth = 1; x.fillStyle = '#555'; x.font = '11.5px ' + FONT;
		x.beginPath(); x.moveTo(l, t); x.lineTo(l, t + H); x.lineTo(l + W, t + H); x.stroke();
		const tick = (v, x0, y0, x1, y1, tx, ty, log) => { x.beginPath(); x.moveTo(x0, y0); x.lineTo(x1, y1); x.stroke(); x.fillText(ticklabel(v, log), tx, ty); };
		x.textAlign = 'center'; x.textBaseline = 'top';
		for (const v of this.xticks || (this.xlog ? logticks(this.xr) : nice(...this.xr, Math.max(3, Math.round(W / 70))))) { const p = this.X(v); tick(v, p, t + H, p, t + H + 4, p, t + H + 6, this.xlog); }
		x.textAlign = 'right'; x.textBaseline = 'middle';
		for (const v of this.yticks || (this.ylog ? logticks(this.yr) : nice(...this.yr, Math.max(3, Math.round(H / 55))))) { const p = this.Y(v); tick(v, l - 4, p, l, p, l - 7, p, this.ylog); }
		x.fillStyle = C.ink; x.font = '13px ' + FONT;
		if (this.xlabel) { x.textAlign = 'center'; x.textBaseline = 'bottom'; x.fillText(this.xlabel, l + W / 2, this.cv.h - 4); }
		if (this.ylabel) { x.save(); x.translate(13, t + H / 2); x.rotate(-Math.PI / 2); x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(this.ylabel, 0, 0); x.restore(); }
	}
	clip(fn) { const x = this.x; x.save(); x.beginPath(); x.rect(this.l, this.t - 1, this.W + 1, this.H + 2); x.clip(); fn(); x.restore(); }
	line(xs, ys, c, lw = 1.6, dash = null) {
		const x = this.x; if (xs.length < 2) return;
		x.save(); x.strokeStyle = c; x.lineWidth = lw; x.lineJoin = 'round'; if (dash) x.setLineDash(dash);
		x.beginPath(); xs.forEach((v, i) => x.lineTo(this.X(v), this.Y(ys[i]))); x.stroke(); x.restore();
	}
	dot(v, w, c, r) { const x = this.x; dotAt(x, this.X(v), this.Y(w), r, c); x.strokeStyle = '#fff'; x.lineWidth = 0.8; x.stroke(); }
}

// ---------- animation: ▶ Play / Pause and ↺ New random numbers ----------
// w.step() advances the animation and returns false when it is finished
function controls(root, invalidation, w) {
	let raf = null, on = false;
	const loop = () => { if (!on) return; if (w.step()) raf = requestAnimationFrame(loop); else stop(); };
	const start = () => { if (!on) { on = true; play.textContent = '❚❚ Pause'; raf = requestAnimationFrame(loop); } };
	const stop = () => { on = false; cancelAnimationFrame(raf); play.textContent = '▶ Play'; };
	const play = button('▶ Play', () => (on ? stop() : (w.done() && w.reset(), start())), 'mc-play');
	root.append(bar(play, button('↺ New random numbers', () => { w.reset(); start(); })));
	invalidation.then(stop);
	return { stop, start };
}
// elapsed animation time in ms; pauses do not count
function timer() {
	let t = 0, last = null;
	return { reset() { t = 0; last = null; }, ms() { const now = performance.now(); if (last !== null) t += Math.min(now - last, 100); last = now; return t; } };
}


// ===================================================================== real data
// Heights: Geodaten Sachsen (GeoSN), DGM1 (2025); trails: © OpenStreetMap contributors
const PROF = [109.0, 109.1, 109.2, 109.3, 109.4, 109.5, 109.9, 110.5, 111.5, 112.7, 114.0, 114.9, 115.5, 116.1, 117.0, 118.2, 119.9, 122.1, 124.7, 127.2, 129.5, 132.1, 136.4, 143.1, 150.0, 154.7, 157.0, 157.5, 156.9, 155.3, 152.7, 150.6, 150.5, 151.9, 153.9, 156.4, 159.6, 163.2, 166.8, 170.3, 173.9, 177.8, 182.2, 186.6, 190.5, 193.4, 195.0, 196.2, 198.5, 204.6, 214.4, 223.9, 229.4, 232.0, 234.3, 237.1, 239.9, 242.4, 244.7, 246.0, 245.5, 244.0, 243.4, 243.6, 243.9, 244.0, 244.1, 244.3, 244.7, 244.9, 245.1, 245.1, 245.1, 245.1, 245.0, 244.9, 244.9, 244.8, 244.9, 244.3, 240.3, 230.3, 215.2, 198.1, 181.8, 169.3, 160.4, 152.9, 145.4, 138.2, 131.4, 125.0, 118.6, 112.0, 105.3, 98.6, 92.1, 85.8, 79.6, 73.4, 67.2, 61.4, 56.2, 51.4, 46.7, 42.2, 38.1, 33.9, 29.4, 24.6, 19.7, 15.1, 11.3, 7.8, 4.5, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 3.6, 4.6, 5.5, 6.5, 7.4, 7.9, 8.1, 8.3, 8.6, 9.4, 10.8, 12.8, 15.1, 17.7, 20.4, 23.3, 26.1, 28.9, 31.7, 34.6, 37.5, 40.4, 43.4, 46.5, 49.6, 52.8, 56.2, 59.7, 63.3, 67.2, 71.5, 75.9, 80.1, 83.9, 87.3, 90.5, 93.7, 96.9, 100.1, 103.2, 106.3, 109.2, 112.0, 114.7, 117.3, 119.6, 121.3, 122.4, 123.2, 123.9, 124.7, 125.4, 126.1, 126.7, 127.3, 127.9, 128.5, 129.1, 129.6, 130.2, 130.7, 131.1, 131.4, 131.8, 132.2, 132.5, 132.8, 133.1, 133.3, 133.6, 133.8, 134.1, 134.5, 134.9, 135.3, 135.8, 136.2, 136.7, 137.1, 137.5, 137.9, 138.1, 138.3, 138.5, 138.6, 138.8, 139.0, 139.2, 139.4, 139.7, 139.9, 140.1, 140.4, 140.6, 140.9, 141.1, 141.4, 141.7, 142.1, 142.4, 142.8, 143.2, 143.6, 144.0, 144.4, 144.9, 145.3, 145.6, 146.0, 146.3, 146.6, 146.9, 147.2, 147.5, 147.8, 148.3, 148.8, 149.4, 150.0, 150.7, 151.4, 152.2, 153.1, 154.0, 155.1, 156.4, 158.0, 160.0, 162.2, 164.7, 167.6, 171.2, 175.4, 179.9, 184.9, 190.1, 195.3, 200.6, 205.9, 211.7, 218.1, 225.0, 231.7, 238.7, 247.0, 257.0, 268.2, 279.5, 289.1, 294.6, 295.8, 293.7, 289.1, 283.3, 277.8, 273.8, 272.5, 274.1, 274.5, 269.4, 259.3, 247.0, 235.1, 225.5, 219.0, 214.8, 211.9, 209.2, 205.9, 202.0, 198.0, 194.4, 191.1, 187.7, 184.1, 180.5, 177.1, 173.9, 171.0, 168.2, 165.3, 162.2, 158.4, 154.1, 149.6, 145.2, 141.3, 138.1, 135.5, 133.3, 131.5, 129.7, 127.9, 126.2, 124.8, 123.6, 122.3, 120.8, 119.1, 117.2, 115.4, 113.6, 111.9, 110.4, 109.2, 108.3, 107.5, 106.8, 106.1, 105.3, 104.5, 103.7, 102.8, 102.0, 101.2, 100.4, 99.6, 98.8, 98.1, 97.3, 96.6, 95.9, 95.0, 93.8, 92.4, 91.5, 91.8, 92.8, 93.9, 94.6, 95.1, 95.3];          // height above the Elbe (m) every 10 m along the line Königstein -> Lilienstein
const PDX = 0.01, PL = (PROF.length - 1) * PDX;   // km
const PMARK = {"Königstein": 0.7, "Lilienstein": 2.945};
const TMAP = {"w": 150, "h": 100, "lo": 100, "hi": 430, "d": "enl4eHZ6fX+AgYGAgHx+eHN0cG1ramprbGxsbGxramloZ2ZkY2FgXl1aWFRXW1xdXl5eW1pZWFZWVlZXV1hZWlpaW1tbXFtbWldWU0xCOC0jGxcVExEPDg0JCQkLFCUmKkU1O0tRUVBPUFJSS0pSVVZXWFdWVlZWVlVVVFJPS0U9Q0E6OUZQVFNRUE9PUFJTVFNRU1ZafHt7enl3fH6Bg4SDg4GAgn55eHZ2cnFzcnBvbm5ta2ppZ2VjYF5bW1hWWVhdYGFhYWFhYF9dXVxbXFxbXFxdXl5eXV1eXVxcWlhWUkQ5LiQdGBMSEg8ODgoJCQkRHicoL0g4Q1BSVVVSUlJUUk5RVlhZWlpZWFdWU1FSUVFQTElEPDk3OkFMU1VUU1JTVFVWV1dVVllcgH5+fXx7eX2Ag4WHh4aFiIiDi4qDf3yAe3VzcnFvbWtpZ2RhXlxaV1hcXVtbX2JjY2NjY2JhYWBgYGFgYWBgYWFgYGBfXl1cW1lWSTwzJyAZFhEQDw4OCwkJCQ0bKC0sOEo9RlBUVlhXVVRUVVVUVFdZWlpaWVlXVU5NTk5OTUpHQz85Nj5GT1RVVVVVVldYWVlaW11dg4OBgH9+fXp/goSHio6PkZCNip+jj5iXhn55dXRwbWtoZmNeW11eXl9gYF9eYGJkZWVlZWVkZGRjY2NjY2NjY2JiYWFgX15dW1lRQDcrIRoXEA8ODg4LCQkJCxgmKy42VU9GQUpSVlhZWldWVVZXV1dYWVpaWVlYVU5JRktLTExLSUZANTxCS1FUVVZXWFlaWllZWl1eg4SEg4KBgH58gIOGiZGdoaKho6Cjo6+xkYN7dHFua2lmY2BbXV9hY2NjYmJgYWRlZmdnZ2dmZmZlZWVlZWVkZGRjY2JhYF5dWlJEOi8kHBcQDxEODgwJCQkLFSYsLS9VWFdSS0dLU1haWlpZWFdXWFhZWVlZWVlYU1JSTENESUpLS0hANDo/R05SVFVWWFlaWVdYXF5fgoSFhYWEg4KAf4GEh4uRlJSVkpqPma2minx1cG1qZ2NiXlxfYGNhZWVlZWRjYmVnZ2hoaWlpaGhoZ2dnZmZlZWVkY2NhYF9cU0Y7MCYeFxAPEQ4NDAkJCQoRHiYuMVVbWlhXVE9NTFRXWVlZV1dXV1hXWFlZWVlXVFhVUUtGPERISUhANDc9Q0tQUlRVV1hYWFZYW15fgYWFhoeHhoSDgoGDhIaKi4yMjp1/kqCJgnpzbmZjYmNkY19gY2VjZmhoaGdlY2ZoaWpqa2tra2pqamlpaGdnZmZlZGNhYF1SRz0yJx8YEA8QDg0MCQkJCg0cKCoxPVxdXVtZV1ZUUE5TVlhZWVZWVVVWV1hYWFhZWVlYVVBLRTw9RUZEMzg8QUhNUFJUVVZWVlZYW11ffH6AgoaLjIiGhYODhISGh4iIiIR2eYJ9fHh0bmhpamlnY2BiZmdnaGlqamloZ2dqbGxtbW1tbW1sbGtramlpaGdmZWNgWlFIPTMoHxgQDw8NDQwJCQkJDBcpLC05W1xdXl1bWllXVlNRUVVXWVlZVVVUVFVWV1ZXWVlYVlJPSUM+PUJENjU6PkVLTlBRUlFQU1NWW11feXp7fX+DhomLioeFhIWGhoeGgnRtb3R1dnZ0cW9ubWxqaGRkaGlpaWtrbGtqamprbm9vb29wb29vbm5tbWxqaWloZmRgUkg+MykfGBAPDg0NCwkJCQkMEiMsLjxeX19eXV1dXFtaWVhXVVJUVlZXWFZUU1NTU1RUV1lYVlNQTEZANjw/PDM4PEJHSkxLTlNVV1laW11ednZ3eHp9gIOJj4uIhoiHh4eJiHZtaWxvcHJzcnJycnFua2Zlampra2psbW1tbW1ub3FxcnJycnJycXFwb25sa2ppZ2RYTD80KiAXDw4NDQwJCQkJCQwVHywxOlheX19fX15fXl5cXFtaWVdWVlVVVVVUU1NSUVFRU1RVVFJQTUg/OzU4OTE2OT0+R0xPUlVXWVtcXV5ec3R0dXZ4e32AhoqJh4aFg4WGh3ZpZGZrbG5vcXJ0dHNwbGRqbGxtbG1tbm5vcHBwcXJ0dXV2d3V2dnRzcnBvbm1raF1QRDgrHxYPEQ0MCgkJCQkJDBMjLC03S1lbXF5eX2BfX19eXl5dW1pZV1ZWVlVUVFNSUVFQT09QUE5MSEZEPTgzNDQzNTxDSk5RU1ZYWltcXl5ebnFycnN0dnh6fYKHhYSDgYB4dmxlYGNkaWprbW9xcnNxamhub25ubm5vb29wcXJyc3R0dnh4eXh3d3Z1dHNxcG5qX1NHOSwiFw8SDAkNCQkJCQkMGCMtLjBBT1hZWltcXF1eX19fX15dXV1cWllYV1dWVVVVVFNRUVBQUE9OTUtIPzs6OTIwNTpASE5RU1VXWVtcXl5fcm1vcHBxc3V3enx+f4CAf3pubmhjXV9kZmhpamxucHFxcHBxcHBwb29wcHBxcXJzdHV1dXZ2d3p5d3d3dnVzcWhbUEQ4LCAVDw8JCwsJCQkJCQ0UJiktNT1QU1ZYWVlaW1tcXl9fX15eX19eXVxbWllaWVhXVlZVU1NTU1JQTEhGREFAPzovMjc9RU1PUVNVWFpcXV5fc3Bra2xub3Bydnl7fX5+fXRtZmRiXF9hYmNlZ2lsbW9wcXJycnJxcXFxcXFxcnN0dHV1dXV2dnd4eHh4d3ZsYFZKPzMpHhASDAkMCQkJCQkKDBciKy40QlpbW1pZWllaWltbW1xdXV1fX19gYF5dXFtbXF1bWVdWVVRUVFNST1BOS0dGRUM4LTU7Q0lLTE9TWFpcXV5ecnBtaGVnamtrbnF1eHdwb29pY19eWlpcXV5gYWFmaW5vcXJzc3Nzc3JycnJycnN0dHR1dXV1dXZ3d3Z0bGNZTkM5LSMVEQ8MDQsJCQkJCQwMFCAqLTJBW11eXl1cW1taWlpaW1pbW1tbXF1eX2FiX11cW1tcW1pXVlVUVFRUUlJQTUhDQD48Mi84QEhOUVRXWVtdXl9fcXBvbGdhY2llZWZoaGlmZmZkYVxZWV5eYGJkZ2hnZmhucHFzc3R0dHRzc3NycnNzdHR0dHR0dHR0b2lhWU9GNTEoGxIREBAKCQkJCQkJDQ0WHiUsNUhdYl9hYF9dXFxbWlpaWltaWllZWlpbXV5gYmFeXFtbW1pZV1ZVVFRUVFNRT0hCOzY2Li03P0tRVFZYW11eX19fb29vbmtlXVtaWlxeX2BfYGBgXlpbXWBiZWdpamtsa2trbnFyc3R0dHRzc3JycnNzdHR0dHRzcmtkXFVNRTwTGRMTEhAQCwkJCQkJCQwNEBohKTM6SVReX19fXl5dXFxbW1paWltaWllZWVlZWlxdXmFhX11dXFtZWFZWVVVVVVRTUUtFQD05Ly02PUhQVVhaXF1fYGBfbGxsbGtoYlxXV1ZYWVpbXF1cXFhXX2FkZ2lrbG5ub29wcHFycnNzdHNzcnJxcXJyc3R0dHRuZFpTS0MgHRQWERIQDwoJCQkJCQkKDRMWHCQrOENHTl1dXl5eXV1dXFxcW1paWlpZWVlZWVlZWVlaXF5gYF5eXVtaWFhYV1ZWVldVU09JREE7Kiw1O0NNU1daXF5fYGBgamlnZWVgYWRgVFRVVVZYWlpaWVVYXmJlaGpsbW9wcXFycnJycnJycnJycXFwcHBwcnN0cWddVEpBIBMVExQSDw0KCQkJCQkJCQ0PEhccKzM4QE9YW1tdXl5eX19eXV1cXFpaWVlZWFhYWFlZWFhZWlxdXl5dXV1bWllZWVhXV1dXVVFKQz07Kys0OUBKUFRYW11fYGFgZWBdW1lYWFhYV1RRUVNWV1dWU1dcYGNmaGpsbW9wcXFycnJycnJxcXFwcG9ubm5ucHFpX1dORBQZExYUEhAOCwkJCQkJCQkNDhAWERQlMTVHT1hgX15eX2FhYWBfX15dXFtaWllYWFhYWFhYWVhZWVlaXF1eXV1cXF1bWllZWFhYV1RNQzw0LyowNjxFTVJWWVxdX2BgXVtZV1VUVFRTUlFPT1FVVVJVWFteYWRmaGprbW5vcHFxcnJxcXBwcG9vbm1tbGtqaWJZT0Y8FhMUFRIQDwsJCQkJCQkKDg4RERITFjI2Nj5QYGBgYF9fYGFiYWFhYF9eXVtbWlpZWFhYWFhYWFhYWFhZW1tdXV1bW1xfYF5cWllZWFVORDw2MSstMjhBSU5TVllcXV9fWFhWVVNSUlFRUE9NTU9QTVVXWl1fYWRmaGlqbG1ub29wcXFxb29ubm1tbGtramlfWVJHPTMUFhcREA0KCQkJCQkJCw4OERQYExQjMz1HRERQXmFhYWFhYWFiY2NjYWBfXl1bW1paWVhXV1dXV1ZXWFhYWFpbXFxcWlpcX2BeXFpZV1RPRDw2MS0lLTQ8RUtQVFdbXV5fVVVVU1JQT09OTk1MTExMS1FUV1xeYGNkZmhpamtsbW5vcHBvbm1tbGxrampqaV5RRz81KxQUEBELCQkJCQkJCg4PDg4PEhgRHiowQUtTVVNTWGFiY2RjY2NjY2NiYWBgXl5dXFtaWVlYV1ZWVldWV1dYV1dYWlpbXFpbXV5eXVtZVlRQRj03NDAqJSwyQUlOU1ZZXF1eVFRTUlBPTk1MS0tKSUtKTE9QUlVZXF9hYmVnaGlqa2xtbm5ubGxra2ppaWhoZFRFNi4UEw8RCgkJCQkJCQ0PDw4PDxEWGhkpMDg8RFZeZWNgYWFjY2VmZmVkZGNjYmFfXl1cXFtbWllXVlRUU1VVVFVWVlZWVlZXV1hZWVlaWlpYVlNQST86NTEnJiAsOUhNUVRXWVtbU1JRUE9MS0pJSUhHSEdHSkxNT1FTVlpcYGJlZmZnaGlqamtra2ppaWhoZmZjVUg5KRoTEgsKCgkJCQkNDw8PDw8RFhkeJCozO0NNT1hnZ2ZlZGRkZGVmZ2ZmZWRjYmFfXl1cW1pZWVhXVlJOTU9SVFRTU1RUVFNSUU5OTk5QUVJRTkhCPTcwLCgtLykeLTxJTVFUVldXUFBQTkxKSUlLS0pJR0hFR0lLTU5QUlRXW15gYmNkZWZnaGlpamloZ2dmZGJWSDorGhENCgoKCQoLDg8PDw8QERQZHSInLzU7R1FXXmFmaWdnZmVlZWVnaGhnZmVjYWBfXl1cW1lYV1dWVVRUUkxKS0pJSUlJSEdGQ0JAPz9AQUFAPj04My8zMzM1NC8mITFCSU1RUlNRTk1NS0xPUE5RUE9QT01LRkRISkxOUFFTVlhcXmBhY2RlZmZnaGhnZmVjYlpKOy0eEgwKCgoKCg0PDw8PDxETFxwhJisyOUBIT1pjampqamtqamlpaGlpaWloZ2ZkYmBfXl1bWVhXVlVUUlJRTklPTUxLR0NEQ0BBQkJBPz49Ojo4NzY3OT0+OTo5ODIqGio1RkpNT01KUE1MUVFQUlNTU1JRUE9OSUZERkhKTU9QUlNWWlxeYGFiY2VlZmZmZWRiW01AMCESDAoKCgoLDhAPDg8QExcaHyQpLjQ6RE1VW2FrbGxsbW5tbW1sa2tramppZ2VkYmFfXl1bWllYVlVUU1FLTk9VVlZWVlJQT09QT1BOTElGREFAQEBESEtEPz47OTUuICM3Q0dIR0RDUVJTVVVUVVVVVVRSUVBPTUtFREVISktOTlBSVFZbXV9gYWJjZGVlZWNfUkM1JhMMCgoKCgwPDw8OEBMYGx8iJywyNz5GTldgZ21ubm5ub29ubm5ubW1sbGtqaWdmZGNiYF9dXFtaWFdWVVVOVlNWWFlZWltaWltcXV5dXFpWU09OUFFVV1JJQz48OTYsHyExOj9APjtCWlhWVVhXVVhaWVdVU1JQTk1MR0NDRklKS01OUFJVWFxeX2BiY2RlZWRiTz0sFw4KCgoJDA8PDw8RFhsgJCgsMDQ6QUlQWV9pb3FxcXFxcXFxcXBwb29ubm5tbGpqZ2ZnZGFgXl1cW1lZV1ZOVVdYWVpaW11eX19gYGFiY2JiYV9gX19eW1dQRT03NjEkGCEqLzIzOUJKX11aWVpYVVtcXl5bWFVSUE5NTElIRUNGSUpMTU9QU1daXV9gYWJjZGRYRjMhEgsKCgoLDw8PDxMZHSIoLTE1OTxETFNbYmpucnR0c3Nzc3Rzc3NycXFxcHBvbm1sbGpqaWdlY2FfXVxbWldWT1ZZWlpbW15gYmJiY2NkZWZmZmZlZWRjYFtUST82MCcbGig2Njg8QUtVZWNgXVxaVl1fYWJiX1tXU1FPTkxJRkJDQ0ZISkxNT1NVWVxfX2FiY2NNPCkUDAoKCgsPDw8QExogJiwxNjxBRUlPV19lbXF0dXV2dnZ2dnZ2dnV0dHR0dXV1c3NxcXFxcG9qaWZiYF5dXFpYWFhZWltbXF1fYmNjZGVkZGRkZGRiY2NjYl9YTUE3Kx4WIDA5Pj9BR1FWaWdlY19cV19kZGVlZGJdWVVSUE1LSkZFQ0FDRkdJS05RVFdZX2BiZFRDMiASCgoKCg4PDxAUGiAnLzY9QkhNUlZWYmpucXV1d3d4eXl5eHh4eHh4eHt9fX57fHp5eXp8eXRxbWlmZGFfXlxcW1tbW1tbXF1fYWJjYmBcV1NQUU9OT09RUVJTTkA2KRgTIzI4PkRFSE9UbGtqaGVgXVljZmdmZmVjYFtWVFBOS0pHRUNBP0NGSEpNUFNWWV5jWUg4KBQLCgoKDBAPEBQaISguN0FKT1VaXmJkY21wc3Z3eHp6e3t7e3t8fHx9fYOHjIaGiIWDhYaHh396cW1qaWVhYF5eXV1dXV1cXF5gYl5XT0pGQz89PTo5Ozs8PT4+PTozJRcTIS42Oz9ERktPbm5sa2pkYV5eZGVnaGhnZV9dWVZSTkxJR0VDQTw6Q0ZIS05SVllaTj0rHBIKCgoMDg8PExogJi82QUxVW2BkaWxtbm9xdHd4ent8fH19fX5/f3+ChouUmpKTlZKRmZeVlIp+dXBua2hlYmBfX19eX19gXlxUUEpEPTg0MC0qKicmJygpKisqLCsqJBYSHCkzNzs9QUdKcHBvbmtraGFhYmRoaWhnZ2RjYFxXUk9LSUdFQ0A5OEFERkhMUFRRQjEgEA0KCgoNDw8SGB4kLDY/SFNeZmpsbm9xcnN0dnd5enx9fX5+f4CBgoSGkZOgq6ChoaGnqqqloI+IgndzcGtoZWNhYGBfX19iV0xEPCYkIyUhHx0aGBcVFhcZGRoaGxwbGhMTGicvNDg6PEBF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jo6RkZGRlI+OjYyKioiHhIF3d3h1cWtnZmZkam5ydXd6fH59f4KHjZ2gobPBxcbGrqqnpZ+ShHpybGpkWlNPTEc9Ni0gFhMPDxokLzpCREVGRkhJSUpLS0xNTk9OTk9PT01NTEtIR0I9QERGSUpJSExQVl1iZmFVST89S1poaWloZ2dnZmZnZ2hoaWprbGxsbGxsbGtqjo6QlJOUkY+OjYyKiYh9eHd7gHl2cm1jY2Rmam5xdHd5fIGDgoKEiJOfoKK3pZ+clJWPjJCJgHt6c29qZWJeVkw/MyYdFRAMEB0mMz1HTk9PUFFRUlJTU1RVVVZVVFNUU1JSUU5OTUtDQklOTk9NS0xNTlRdZGlgVEo/RVVjampqaWhoaGhpaWlpaWpsbW1tbGxra2pqlJSTk5KRkI+NjIyKe3qEhYKBfnl2cm5pYGRmaW1wc3Z4eXyDiIeChIySk5eTkI2Kg4F+e4B7dXVzcW9saGNeU0U3LSIZFBAPFBYiMD1IVVtbXFtbW1xdXV5eXl9eXF1aWlhXVlJTUVBISExRU1NSUE9VVFBVYGdqYFNIQU5gbGxsa2pqaWlqa2trampsbW5ubWxsbGdklJSTkZGQj42MiX2JiISGhoSCgHl1cW1pZV5laWxvcnV2d3l9hImIgYCAgICAfHhzcW9sam5tbGxra2xraGBaTUAzKSAXEA8UIBYgLDlFU2BmZ2dmZmdnZ2dnZ2dmZWVkYl9dW1hYVlRNU1VXWFlYVFFZXVhTXGZraV5SR0hXZ21tbGxra2trbGxsa2tsbm5vbm1qamtplJWVjpCQjYmGiIuKiIiGhIOCf3p1cWxoYl1jZ2ptcHN0dnZ4fIGEgXJsamtpaGdjYV9dW11eYWJkaGtraWZgT0ExJhwXDw8cJh8ZKDZBT15pbnBvb25vb29ubm1tbGxqaWZkYV9fXFdRW2BfYF9dWlRaYF1UWmZrbmhdUUZPYG5vbm5tbGxtbm5tbGxtbm9vbmxsbWxrlpeVlIuOjo2NjYyLioqIhH9+f3t1cGtmYlhgZGhrbnBydHV1c3BsaWNbWVlbV1ZSUVBOTE1QVFdhZmlramddTDsuIxsTDRAgKicaJjNBS1lodXp6d3Z3dnZ2dnZ0c3RycG5qaGdnY1lVYGhnZ2dlYVpbYl5WWmdtb3BoXVBLWGZvcG9vbm5vb29vbm1tbm9vbm1ubm1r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o6OioqKioZ+goJ+gn6OioaCdkIWAfXp4dnRxamVfVUM3LSMiLDlFU2Jwen5+fX+BgHp0aFxQR0E7NTAsKyorLzQ4PURPUV5nY19bYWVrdHt9f4GFi4+Wm5+jpqioqaqqqqqopqalpKKempeVk5KRkI+OjYyLiYmIh4aFg4KBgH9+fnt2dnl6e3t6e319e3t7e3t7e3t4pKWmpqWlpKOjoqWko6SioaCfk4eIgn17eHZzb2hhVEM4MSMlLTpFVGRzgIWIiouMiYN8dGZaUElEPjo4NTY2OT1BRUxRU2ZwZmFcX2Rob3h9f4GEiI2Ump+jp6mqq6usrKyrqamoqKaknpuVlpSTkpGQj46MjIqJiYeGhYSDgoGAf356eHp7e3t7e3x9fXx8fHx9fXx5pqanqKampaWlpKOjpKSjoqGflpiehoF+e3d1cmtjVUU6LyUmJjpGU2RygYySlJaZlI6HfXBkW1RNSERBQEBBQkZLUVdfaWpxa2NfXWJma3F4fX+Ch4yTmZ+jqKqrrK2tra6tq6urqqmnop6Zl5eVlJOSkY+PjoyLiomIhoWEg4OCgYB9enx8fHx8e3x9fX19fH19fn15p6ipqKinpqampqWkpKWkoqGgnZqPiYSCfXl3dHBmVkc7MCYkLDpEUWJwgZCkpaWlpZqSh3xxZ19YUk9MSkpLTVFYYWdpcXJyb2diX2BlZ2xxdnuAhIqQlZyhpqutra6ur6+traysrKuppaCcmpiXlpWUk5GQj46Ni4qJh4aGhYSEgoF/f39+fX19fHx8fX1+fX5+fn15qampqamoqKiop6empaWlpKSioJuTjIiHg3t5dnJpWko+MikhLDhBT15tfImfp6ioqaiekod+c2xlYFtYVVVXXGFmcHNzc3R1c2xmYmFhZWlscHR5foSKkJWaoaetrq+vsK+tra6trayqpqKenJqZmJeWlJSSkY+OjYuKiYiIiIaGhIOBgYGAf359fX19fX19fn5/f357qqqrqqqpqampqaiop6empqalpKOiopKPiH97d3JqW0w/MykjKzRBTVppdoaeqKqqqquqnZOKgXpzbmlnZWVna3BudXt3dnV1dXJrZmRiY2ZpbHB0en+Fi5GWm6CnrK6usK6tra6urqyqpqOgnZybmpmXlpWTkpGPjo2LioqJiIiHhoSEg4OCgX9/fn5+fn59f3+AgYF/q6urq6uqqqqqqampqKiop6enpqWkpKObjIN8d29lV0xBNisjKS8/SlZmdIWdqaysrKysq6OVjoiBfXl1c3N1eHp4eHp7e3Z3d3Zya2dlZGRmam5ydnuAho2Tl5yhpKeqrK2sra6vrq2pp6Sin52cm5mZmJaVlJORkI6NjIuLiomIiIaFhIWFg4GAgH9/f35/f4GCg4WCrKysrKyrq6qqqqmpqampqamoqKempaSkkYZ+cmZYTUU8MiooJio8SFNicYKQqq2urq6urq2tmpKMhoSDgH+BgYGAfn1+fXt4eHh4cWtoZmZmZ2twdHl+hIqQlZmdoKOkpqenqKmqqqqop6WkoZ+dnJuamZiXlZSTkY+Ojo2MjIuKiYiHh4iIh4aEgoGBgICBgYGDhoaBra2traysrKurq6qpqaqqqqqpqKemmZKQjYR7altORTwxMC0oJCo5RVBebn2Nnq6vsLCwsK+vr6aUjoyJh4WFhYSEgoGBgH17enp6eHBramlnZ2pucnZ7f4aKj5OXmp2foaOkpaanqKenpqWkoqCfnp2cm5uZl5WUkpGQkI+OjYyLiomIiIiLi42LiYSDg4ODgoKCgoF9rq6urq2trKyrq6uqqqqqqJ6Xko2Jh4N/e3FoXVBHPjQ5PDcsIiczQk1ZaXeIlKGvsbGxsbGxsbGflY+Oi4qJiYiGhISDgoF+fHx7enNubGtqaWlscXV5fYGFiYyQk5aZnJ6ho6SlpaampaWko6Kgn56dnpyamZeVlJKSkpGQj46NjIuKiYmMj5GRjomHhoWEhIOBfnhz", "line": [33.1, 80.1, 106.0, 25.4], "Königstein": [47.1, 69.6], "Lilienstein": [92.0, 35.9]};
const SMAP = {"w": 100, "h": 150, "cell": 40, "x0": 448000.0, "y0": 5642000.0, "lo": 180, "hi": 540, "d": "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XlpVVFBLRD02PzgwKDM4PkJDQkE/OS89Q0ZISkdCPz48ODc4OjAtLTw3Ozg8PDw8Nj5AQkRCNiU0O0NKVFldY2NoamtuZmRnbXN2fm5nZGJeW1VQTkxOSEdRVVhaW1tbWExEPGNcW1dSS0Y9OkE/OSgtOkBERkVCOj00PENGR0dFQT8+PDk2MC4yOy45PDw5PD09PTs9P0JDRDAlNz9CRklJS09aYG5ydXh3kIaDdmZgX1xaVlZYVFFRUVBITFBUWlteXVxYUElrZVxYUktFQj9CQTkpLjtCRklJRUZFPzI8Q0RDQkA/PDs0NTg3ODs2NTs9PDw9Pz4+Pj9AQkM0JSY3PjU3PUtYYpCboJySiHpvZV9aV1VVU1JSUVBPUFBRTUxNUVVaXFxcXFtVd2VeVk5KRURBQUE9KjA9RElMTEtIRj42NTxBQkE/Ozc0Mjg6OTs2PD08Pj4+Pz9AQD8/Pzw7KDEqJSg6Q0hQXmyYpaKOg2dbVldVU1FQUE9OTU1NTk9QUVJSUE9SVVlbW1taUpRpXlNPS0FCQUE9OzMtPUVKTU1MSUdEQDc4OkBCQkFAPzs4OTk8PTc8PkBBQD8/P0BAPzs6Ky08NyonNjc+TV9xop6QemlaUE1OS0xNTUxLSUlLTU1OT1FTVFVSU1RWV1haTkOka1lLQz89NDo0LywsKzhBSk9MSkdCPzpAQDlAQkNDQ0FAPj8/Pz4+PT1AQUE/Pjw9PT46MCs/Q0A0JTtDSE5dc5B+cGRcUktGR0RHSkpHQ0JKTEtITlBSVVZWVlVVVVRUTUE8hXFdVU9ENzg7Ojs0Kys4P0hSS0pJREU9Q0I9OkJERkZGRENDQ0JCQkFAQUJBQD48NzU1My43P0NALiUxREdTXHNqX1VZVU1CQD9HSklGQz1KSkNDR0pPUlVXWFhYVlRRS0JCTZiYalxLOjg8Q0M9NCw2MTtDSUpISUlFQUVEQz4/REhJS0pJSUhHR0ZFRENEQ0JBPzY7Oz4wOEFDQzEmJjlFSllbWk9IUE5COT1ER0pHQzpIRT9ITU9QTlJVWFtfX1xYUURMUlWlhmpZSj0/RklJQDgsMzA2PkFDRklKSERGRkVDPkVJTU9QT09OTExLSkhHRkVCOjxBQUE9Lzk9REQ3MCYoM0RIS0pHRUhANjtGP0REQDs4OTtCQU5RU1VXWl1fYmNgVUtGU1lapYlqV0pBRk1LSEM4LT08MDg3PkVKS0pGRkdHSEBKTVFUWltZVVJRUE5MSkhAPkJCQ0E+Ni8+REdFRD4yJigzPEM+NDY1MzM/Pzo7NzQ4Oz1ITEdEUVRYXmJgYmNcT0dHUk9UXaJsYFRLTVVTTElFNy4+QjouPD9ESEtLS0pMTk9JRlJaY2luaGRcVVJQTkxDSUhHRz4+ODQ0O0NJSkxMRDEoJygpKy0rLC4zNjUyMzQ9RUA/QU5PSUZOVVpfYWRjVkpMUVVXVVVyZl1YVlpZVE5IPy47PUc/MC4wPkVLTE1RVFlYUERPW2Z1lJWCaVlSTEdESE1NS0hHRUMzQkNLTlVaV1NDNzMvKykpKSotMC8wMzRGSUtGQU9IUVNRTlRdYmNkYFVJT1NVV1pccGZiYGBfWlJKPTk1PkZIRDs8QDM5R0xQWF90clpKRlBWXWl0c2dXUk5PSE9RUlBOTkxBNUVOU1liaGZYTEg8MzAtKyoqKy0yPEI3PEdNT01KUFNVVldYXmRlYl5STUlKT1RYW3VvbG1sZVlQSUM1M0JISkE2O0ZEPDk9SlBTV11cUU5LTVNYXmFhWlhUUUxTVFVUU047Nz1MUVtnd29hVkxFPTo1LzQvKjE3QExOP0RLTFFUU1ZZWl5dXWZmZmRfUVRRTEtQVlqboqKPbmRaT0M/MTtFS01AM0FJSkRHRkJESFJhaGBYVFFTVltgaGJhWFRSVVZXV1A8SUNNT1Zmc29lXVROSEVAMjRALSo0QUpTVUhPTldXW1tcXWRraWRpampmX1dYVVFMTldZopZxaGJdVkpEPTI9RExHNjdCT1JPRlRTUFFSaZJxZ2FaWV1mb3dxbFxVVVVTVElATVFPVFxfaHVyaWFXVExGPDQ7Pi0qNEVMWVtSWFxgaGppa25ydXBtbm9uamJdW1dWUU1WW6V4aFpXUU5EOjJAPUlOQD9AOk9WVFNUYmFeXWB3pomEamZqjKShmW1gVlZOUU9OTFZbUl1nbnSHdGtlYFlTUT08ST0uKzRKVFxoYGFrc4OCgYGGhoh6dXh8dm5nY19dWVZRVVyWdWZWTUA+QjQ/Q0xOTztHSDtEVV5eYWSHmWxmapSXj5OblKydlHJiW1VSVFdeW1JcYWBmfqKOe3BqZmNeWEU7RFA9Lio2RFNdaWxsc3mEiY2OkJSTiISEf3hvamZhXlpXUlRcpXVoXVJMPzU7RUtSU0Q/UFREPE5dZXN5ip6cjnd7k6SbrqCwrp9vZmdgX2JiZ2FbX3yNc6KPgHhtaVxYXllEQFJKPS4rMTdEWl9ncXZ7hYyTmZ6alY6IhYJ2bGllX1tZVlFVW3BmYFlORDdARkxTWlhFR1NdVEhCU2JviZaSmpGJeYWnrK6wrZN8en12cXBwcXxuaWyRhaCRfHx1a2phWUxJS0tZTTstLEA9PkhcaWt1eH2Fj5aYlZKOiIR9cGlhXltYU1RWWFtiWlFLQTlASU9TXGFWTE1bYmBVSkpYZm1+kp2jp5WXq7KusqKUfoaklaubqqyrl42ho5mGfHV2cm5rZ2FTWldZWUY2KzFCUUlIVWFnanB3fYWKjIyLiIN2cW1lX1pXVVdfXl1dVExJREVKPEtTXGNhXVtXXGlqX1VOWmaIkqyvsK+tsJ2wt72wlZ6Kqquxqra5q5KZqZZ/enJscGxtamVeYGNhVkA2LSw6Q1BaV1RXX2RtcnV5foN+gn95cW5samllXlVbZV9eXk5SU1JWSz1MW2FoZGVjYmNxdWldVGRxoKOtsrW0sLCxrrm4pa6roK61tra3tqqrpJOJfXRrZWhpbGtoZWZoUDwwKy00Q1JUWl9lZW1wcG9wcnR0c3JwbmxramloYltUX2ViXlpdYWJgXVFJRl1sdm9ycnBudJ52aF1zjo6QmKmvsLaxubG2uqq2rLSvusC6ubOvo5qak52ba1xZZmtraWRkYkUzLDU5OExWWl5hZmpuc3Zwa25vbm9ubWpmY2liXVlWWmdmYVtNaHBxb2ddUUZcaI2mqJionImOp5ZpaHOPrKmrr7K1ub6zt7yyt6++wMC+urayqaOjlIiPdmtkSmBoamhmWEs+LzE/Rj1HUFRbW1lfaHN+dW1paGhoaWpiYl1bWFdZXmdmYl9TS3OGpq18ZlhKUF5pcoKBkaOOi6moioCPd4Csr6+3vrjDurrCubizur27t7Wxs62kioJ2b2liWkdKYmZnZWBJOC02TFdLRUZKTlRganV7in10cW5mYWBfXFtbW15lZ2VjXldTTFR9qIyMh2haVVlTW2JofZeenZChq6iMq6SKh5Onr7O0ub/CwsS+uLi2tK+mqrCxqYZxa2RgWVlQSV9YYV9YSDctN1hfWFlUVlhhanR3foqQgXRwb2FeYWVnaWdpamhhXFZSVk1ao4iFe3JnYmNmY2FeZXSEkaCpoq6snqeunJKinKmxs7W3uLe5vbu0sa6rpZCHhoFyaGJYWk5EPDxDSkpBPjkyLjZNXmNlZGFgYWRqb3qPmYx1Z2NfZ3F0c3FvbGljXFlcXE9UWoaQiYZ/e213dHRxaWh2mqatsKastq+osKyopqupr7K2ub63tLOxrKejrKqegW9rZ11XSkVCPkI+ODU0MjEyNjAvOkJLW1ZUUE5TVmJyho59bm9vYGxxd3x4c29mZWZhXlRWX2CvtLG5sKZ3iZuYgHZ1cJ6ftbuyrbOwq6+yrKyyrrG7tb7Dube0sKykmZCFfnNmWVNNSUpLWFtTPTg6OTo+SUM3Ly8xNj0/Q0pSWl9lcH6Je3Z7bmJrc3d/inp1cW5sZFhUW19rvLylmI2HgIeosaePhnyIn7C2tLO3ta+uubWvrr2xt8K+wry+uLCpp6WgmYZ2b2djX19gW1NEPT9RTFlcXl5LQzA5NTA7U1pfZGxwdnaBkH19jHdlZnJ0eYmMgHtzbmBVW2RocKCZqbaxsoqcsrG6rZOHhZqyrLG5uby7sbO+tbSvwLW+xcW+ure2t7a0ubirkoJybWRcVFZGSElUWV1gYmFeSDc4VEUwOkpZYGxzeYWMjpWCjZF3aGZrcXF3iJCPd2RYWGRwcW+5wLm4qZOUorevrq+2q6iSpaawt7u9vbi4ucDCtbPAwcXAvbq5ubq4ubOrkYJ2amliZGJXXl1fYGJjY2FbPzk7Skk1MTxJU1pga3ycqq2sp6Wkj3RndH19fYyWjHJiWWFwcXBtsaqloKGkorq8xL+9ubSpnJiloKWoqq23vb6/xMW9vcXEv7q4tra2tKmgh4J8dXV0cGpgYWVjZGRlZV5YPjpLTlc7MTpMSk1cZ3eSpZufpKaek5Z+bHaBkpCTmI50YWBncHBvbbmyrKesvLe9xcTBvLavqKGcp6ilrrS5sLW5vsPAwMTDwLu4tq+tta+noaSoiIeaenBsaWpnZGRkYl5KPj9SW1xEMzZJWl5fZnR+j3+AmoqOl5KIeHJ0fI+bno18cWVrbm9vbmvAu7Kxsbm/xMXEvriyrqqnn6y3r6q0uruzwMTDvb7Bvr24t7Wur6Kvqq+1sYmZhoN4cG5nZWJgVUpDQEhWXFdCODI9V2JocnN1eHdveX17kqCWj312d32KnJGGeG9sdHJva2phxcC7ube4wsPEwLu2tLSwqKSxsbqyrrO5u7y+v7y8urq3tra0sa6gmpOJloJ4gXx2bWxnZGBSTUJFTVdcV0Q5NDM3VFteYWdpaWdjYGp1gJuhpaWlfneFjZeOe3Nscnp0bWVlX8rIxcK+v8PFxMHAvbiytaqorbnAu7mxt77Avr6+uLe3tbW1srGunpKGgHVwampxaGRlX11aUEdWVmFgUz83QEk6MkdUUFZYVlpZVGZ0d32Mg4yWpJeCj5eVj35zcHl/d3FmYWDNzMvJxsXGx8XFyMS8rKikprO9vrq5tbm9vbu6vLi1s7Kzs7CqtLS1qJp/fG9gXlxaWFhRTlZdZGZiUDs8SVpdQzQ3PD5AREZJTlddY2lzd4KapKapmJGeoot6c3h+mXtxZGJl0dDPzczLy8rHv7m0sLGsra+vvbq4uLS1uLW0vbm3t7OroK6bsq27uKqggXNpYlxaV1NUWWBkamdjVEQ8S11jXlQ5M0hRS0tPWGFobnWMkKKdnZ2Tpqalp56BfH2MoHxzaGNkctPT0tDPzs3KxcG+vby9t7m8sLO7u7e4sbGwsra5trO1tbOYmKS2xLmkkH5xa2lrZWNkZGNlZWFaVEc8SF1hVUY7NTM5S1ZZXWNtcnN6jYh7dnqOoJqVqKidpZSRh3dsaGZmcnnX1NPS0dHPzcjLx8bBubTAwrm2t7a1tLGurq6ssLSvsLCwl6e0t72vpJ6bfHdwamhmYWBhYFtRRz5BU1tgWUU6Pz01PjtFT1VcY2lvc3NsbHiKj4WapJ6eqKemhHd1c3Foa3mQ2tjW1NPT0c/OzczJwr6/wcC7u7+2trOxuLOvrqmopbCvmJCXn6y3tquXgXNraGFaWllXVFJFPz9OSlhhW0w7R1c5Ok9LQUFGTlheYmVcYHN3eXl+hI2Pk5yrooF4gIF7cm19j9/b2dfV1NPR0M/Ny8e+wsTAvr+5t7Wzs7i1srCupZmUj5SMlZyzoqOciHBpX1dVSEtNQkFAREhQWWFcZlRBQ1FVOzpUWlNKRkVIUlhaVF9mY2ZtdXl8fo+hqJubj6KflHx4f47k4t7a2dfU0tHQzszJw8XDwb68urm6uLm4uLW3sa2kqquxlnl+gY6YhHRqYV5eXU9EQ0VLVFdTXltlal9EP09ZWEM3SlheWlZQSUlLTVFUWGJujZGbkJSRk6msrqumo4R+f5WZ5+bk4NvZ19PS0dDNysfGw8G/vbzBu76/vLu6uLOuoqGuq5t6a3B6gJd/cGpjXlVGRVZXXlpiW2RlbWBRQENUYFNHN0FPWmBhVlJXVVddYGJyjZKdnaCdnKOnp6yuoY+am4Kkquzp5+Xh3NnV09HQzszJx8XCwL/FwL2+v8DBvLiyrayUh5WklnZhY212cmhdV0lHUU5eYmhmbGtkYVhFRVFXYmJcTTo6S1RZXV5aXWVlcHJyeHp7g5GnoJWjnZaepJ2YqaulrK/z7Onn5eHc2dTS0c/NysfFwsDAwb29v8HCwL29ta+YlJWDl6R3aFpaZ2NaSklMV1dSYG1zdnFYTlFSVVxhZ21dTD9FOTxDT1ZYWltgZm9xcWlufI+cinx8gpCemaqvoq6zsaSR9fDq6Ofl4drX1NHQzsvHxMLAvr28vL6+vr2+va+vrq6uf3d+n3dsV1FTUF1UYldnX256gH1gW2JhYWVtdX9sVUNOVEQ8OjtES0hOT1hgY2RwdHp7e3Ryf5CbpqOrsq+ho62pj/fy7Onn5uTc2dXS0c/MyMXCwL68uba3trmurKOWko+RjXtvbWdqXFJeYGFoXGxucm5yhaNyWG91dXV3fZpzXlJYX15TQklCOkFIT1haWF5mbGtpam5ncHqFjqenlJOYiZqkr6338e3q6Obk3dnW1dHPzcnGw8G/vbu3rqqnpZqenqqqlJWXgnRdW1pdaG9xc291fYF9f6R8Zl9ne4SUlIFyYldcZ25pV0pXTj08T05KTlFWWFhaXF9lc3uMjoF8enuDiIKTq7Ku9PDu6ujl49zZ1tPRzszJxsTBv727uLasrKqrrKytqqytonloaG1oXWx5g4F8gI2nrquNc2Fjcm11gqKbjHVeaHl2ZVFaWEI9PTs+Q0JESE5ZYmViY2Zpb3Fua2puc3uhpJySkvLw7enn5eHb2dbSz87KyMXDwb+9vLu5tLm4uLy8sa6Vhn58eZeAbWBsfKaiiIaLt7e2qnRhbXx5eXuHsJR4c3x+bmNiYU0/T0o8Q1dVWVtgX1hQUFBVWF5fZGx7fn14foSNn6nx7uzp5uPf2tjV0c7MyMXDwb+9vb29vLy+wMK3raOaoq2al7Gyg3JpbXuHsqiqprO1s4RzZW9+k5OCnLSchoeMf3x4b1ZDR1lMPjxHSk1TVEtESVJaXmFiZ3d+kKihkn5+o6uu8O3r6eTg3drX08/LyMPBwL65vLq9vr+/wcKzr66wt7WmoKmysaaNc3OTm663t621trelemRrfaamn5alraWnnZKAZ1hJS1VeU0I+PTw9P0FBSlZhanN2bm6NoKiusa6ZkY+dpu/s6uji39za1tLOysS/vLq5s7KzvMHCxL/CxcTBvbysr7CdsrS1rnx0s7eyuLe1qZmfr4FuaHqFoq2yq7i1qYN5cFtZWl9paVlESktMSUE/UV9ndpCmko12eo6RmqSjpa2Vmp/u6+nm4t/c2tbSzsfDvrewtrSura6zvMPGx8bDwLy0s7mwrLK8vLGEmqW1uLm7taeag4J7aXF/nZqnuri5poJxaWBhdHV2emdTSFZYYFxLPktdZXWAj5WSj4qQjoyOlK61tKu26unn5OHe3NrW0s3Jw76zq6yvrLC7wMLEx8fHxLa4wcGzuLCwwL2zsrOnqrOxuLi3o5aEfHJuf5yzsLqymIh/dn12aYKdhG5gUFFmamloTj5EVVxkdIN2bGtscXyMorKztLe3t+fm5OLh3tva1tLOysS+q6CbqKyutsDBwsTEw8TDxMS6w7WztbW5wK64sq+8u7i1r5qSm4VydYO3vLy6pJqIh4eGbWl4iIFuY2lobXpwX00/QEtcZHJrX1laYnaQoqKjpp+nsbTm5eTh4N7b2dbQy8S4////////u7uusLO8vr3Dw7/ExMK7u7y5wcK4uL27tLiysK2xnpB9bHeHnp6rvaSXraqoe39zgaKYent/fn6Ga1ZFRD9ET1tjXlJNX2hsc3R2f4eRpq205eTi4N7d2tfQxLzA////////////oqausLrBw7y/u7q5w8TBwb+9ubW+vLm1q6+mhoJ8c3J/hpChsK+eobewh4GZfIWtn4CLoJCQgmdQXUtFP0NJVE1HTlZYXV9icYGflIGSmOTj4d/c2dbTtbGg////////////////u7i/urO4uLiztba8vb/BwL26ur27u7u7upmJeXV8iI6ksr+4qLGhkYOErIKDr6iFoainhnJoa2RMUU1BQUFCREVGR0pPYWlxcG51kaTj4uDe2cu+wbKW////////////////////rLGwqrOzsLW5tr28vsHDwrnDxsLEvr+9kXh8ioehprrBwba6vLGKnqqFiaqgnquhnXpwg3djX2VhT0BNVFJPUFNVT05UX2Jrdn2R4uDf3NrUsKP/////////////////////////o6OrsKWtqbazucHGyMXCwsLEwrKjt4Z3gKWgqLq3wsCzwLKkqqmhho2otaqqp4B5gY55Z21xY09BS2FmZWVoaGBYVFZpeZKdneHf3djTtKv//////////////////////////////6u0sLG3sLK4xcXIyMa/sqmpmIWAeH6NvKqnwMXDw7mkq6asqpOjs6uynY6PgJ+KeXN6Z1FDREJPZXN2e3x0bGZfYnKAna3f3tzZvKX/////////////////////////////////////wbq5tbvHycnHwLW3u7uzkH9/j7XAwMDByMfCuMSusq+UoKu1oKOynYWjinuDeV9ITFZJQ1NnbH2clZR3dHBpeZOo2dXSyMn//////////////////////////////////////////7q4u7/Gx8W/v7+8uK99e3+tusKwvL/JyL7Fv72vmqCqsba/sJWVq5SKinBcT2JiWUhHV2BufZC0kpKQd3qKoby9yaX////////////////////////////////////////////Ew7y9vsC9ta+wrZqAg4WEhJylnKXCv8jJycLAqa+9prjEvKmTpK+joH9oWltucGRSRFFkdn+VrrqoqYuEhJ21na3//////////////////////////////////////////////8DDvb7AwsS/v76em7OzpIuHiJCYqMHAxsrJw66+xauvxMSxqrS3rquGcFtmfnZlXExIXG99kbG1s6+1oZibppH/////////////////////////////////////////////////xMS/wMHDv7ShoKO+wr+7kY27r6CorLPEy8HFxrfDwsjIxcPCvbeuoHNgcYF9cWhWRlZndH+UlYiVsb24uv///////////////////////////////////////////////////7y/xsPCwLylvLGsvsfEqqOLqL+uore7wc3UzcbGycjGw8C0oo+MiIFsaHuTin9wXkxKXGVtdnt5ia6vm5j/////////////////////////////////////////////////////tLvBxMXAuMG4ubvHwrCZjKS3wbm8vMXHxNHTzsa8wLuolo6Oin1sa3mEqq6HemdSR1FTXWdlcX6BgIKJ/////////////////////////////////////////////////////769vsHGw77EvMG+zMGytY2ov8TDxbm/xs3KysvErai/s7izrJaAcXKImKyTgW9kZ1ZIWllZXWVtcnV/gv/////////////////////////////////////////////////////HyMfDxsTCxsPGwcXAw6yPn7O5xMbGx83ItbW/xbyjq7qyqJWQjnZ6jKm1lH97cmZSSVdqa21xdX6OmZv//////////////////////////////////////////////////////83NycjDxMrNzsbGxcjDn7Wfp6y9vMbJwMTCu6qiqo+ZppyvloNxgZWvq5SMhXFkXk1NYXB7foKHkpGh///////////////////////////////////////////////////////Iy8TJy87P0dDLycWxpKK/wKmkr8LExszNxry9tamsioaFiYN1dYmal6mhiHl4dGtTS1pqd359eYeHf////////////////////////////////////////////////////////7vEycXFydPSz87Etr+ztsTFwbCvtcPHx8a0ra20o6qjjYGAhnSCj6idjYaJgnNlX09RXGdvfIJ2cnL/////////////////////////////////////////////////////////xMS+yNDR1NLMv8W0r7G4vMjHv8PIw7i3sLK/s8LBo46EjY1+i5ibj5aOhHZ3dWhSTU5VZ3VqaXV/////////////////////////////////////////////////////////////xLvM0NHSxsbFx7arwMPFyMvJyMzIx8O1xMSqmJCJkaaNgZmcm5SJfn+Df25eU2BcVFJaYXKEmP///////////////////////////////////////////////////////////6/Fx8fLyMzNy8bCrLTBv7C1xMfKzszFxr6vpqaOkrWyooWenZKPjoyFgG5kY2Zwb2ZfVGp/gYP////////////////////////////////////////////////////////////AvrbBy8bIyMS6tLuvrbG4u7K2wMHIzL/Bs6SZpKevpIuLn56ci4N4c29sdHV5e31zY1VkcP///////////////////////////////////////////////////////////////7i9xa/AyMfGxMXEvbvCxMXBvLizur3HvsO9trW3o5CLmJ6mjn11eoGAe4WNiYODgXL///////////////////////////////////////////////////////////////////+9xcOLjp2ovcPHx8XFwcbJuMjBv7/HysjCx8WynJ6yqbS0oIyEiY2RkI6NmI2Ghf///////////////////////////////////////////////////////////////////////8bEiXmKoauyvrjGqKqTkJaeycrKyszKysOxrbfCsam0lIyFjp+ipZuaj4aFfP///////////////////////////////////////////////////////////////////////////3digIuOkJGMioaCfYKOj5ekucnKxru9yMnIxb7AsIqNk7SpppyLiYiC/////////////////////////////////////////////////////////////////////////////////1lwc3d2dG1lZHGJu5COsqyzu76+y8vHuriwn5GLq7OdkYyGf////////////////////////////////////////////////////////////////////////////////////////01PVFhSWWFti7m2nZWZnbPGysvJx8XFv7qVkaqxopaO///////////////////////////////////////////////////////////////////////////////////////////////////////////Dw7auwbvEvrGwr7CxsLmwoamj/////////////////////////////////////////////////////////////////////////////////////////////////////////////////7vBxcrHw8O/urCblIuM/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////8XHxLLEtrWvlo7/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////kZaatMO/uLH/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////", "trail": "CAYDAQEFCQ0REQ0JBQEAAQIDAQAAAQAAAQIFCAwIBAEDAAQIDBANCQUBAgUJBwMAAQQHCQsMCgYCAQABAAADAQEBAAAEAAMABAIBAAQICggGBgYFBAMCAgAEBQUFAgMHCwsHAwQCAQIEBgkNDg4NCQYEBAMBAQEBAgICAgEABAcLCAQBAwAECAwQDQkGAgEFCAcDAQACBAUHCAkGAgECAwMBAQIDAwQAAQEDAAEBAgQFCAcFAgICAgEBAQADBAIBAQEDBwcHCAUAAQIFBwkKCgoKCwoJCAgGBQUFBQYGBgYEAQIFCQkGBQIBBQgMDAwLBwMABAcHAwACAQECBAUGBgIBAwEAAgQFBwcFAwICBQMDBAUFBQQDAgACAgICAQIBAgIBAgEBBAQEAwQGAQIDBAUHBgYGBwcGBgYHCQkJCQkJCgoJBgIBBQgICAUCAgUJCAgICAgEAQIGCAUCAQMCAQABAgIDAQABBAUHCQoLCAcGBgcDAQECAgEAAQECAgIBAAADAgABAwQDAQEBAAEBAwICAQACAwICAgMDAgICBAcKDQ0NDQ4NCgcDAAMFBAQEAQIGBgUEBAUIBQIBBQgHBQIBAgQDAgECAAEDBQcICg0ODgwLCgoIBAEBAQIDAwQFBgYGBQIBAQQCAAEBAgQDAwQEAgACAQEBAAEBAgEBAQECAQIFCAsOEREOCwcFAgECAwABAgECAgIBAAADBwcDAAQHCgcFAgADBAYFBQQFBggKDA4QEhEPDg4NCgYCAQIGBgcICQoJBgMAAgAEAgADAgECBAcIBwUDAQIDAwACBQYEAAQCAQMAAgUIDA0ODAgFAgECAQEEAgECAQICAgMEBQgIBAEDBwoKBwQCAQEFCQgICAoMDQ8RExIREBAPDgsIBAECBgoLDA0LCAQBAgQABAEBAwUDAQIFBwYFBQUFBwUCAQQHBQMFBQUFAgAECAkJCgkGAwABAwMBAQIBAQICAgIDBAUGBQIBAgUHBgUCAQMEBgkLDAwNDxETExEODQwMCwoKCQUCAgUJDQ8MCQYDAQQCAQMBAQIGBgMAAwUCAQEJCQsHBAECBQgHCAkJBwMBBAUFBQcGAwEBAwYHBAMCAgICAgIBAQABAwMAAgEEBAICAQEBAgMGCAsOEBMUFBEOCwkICAcGBgYGAwEEBwoNCgYDAQEBAAEAAgEBBAcDAQECAQIDDQ0NCQYCAQMHCgsNCwgEAQEBAQIFBAEBAwYJCggGBgYGBgYGBQEAAgEDAQIBAgIBAgQDAgEBAgUICw4RERAOCwgFBAQEAgIDBQQBAgUHCgkFAQIDAgEBAAACAQMFAgECAQIFBRERDwsIBQECBQgMDw0JBgQDAwMBBAIAAgYJDAsKCgoKCgoKCQUCAgUCAQABAQEBAwYIBwUDAAACBQgLDg0MCwkFAgEAAAECAAIGAwECBQcJBQECBAQDAgIEBQECBQECBAIAAgEVFBENCgYDAAMGCg0PDAkHBwcEAQIAAgUICggHBgYGBggKDQoGAwEEBQIBAQUFBQYJCwsIBQICAAIGCQoJCAcGBAECBAQEBQICBgYDAQIFCAYCAQEBAgABBAYCAgQAAwMFAgEBFRUTDwwIBQIBBAgLDg8NCggGBQIAAAMGCAYFAwICAgMFCAsLBwMAAwcEAgACBQgKDA4OCgYDAQIBBAUGBQQEAgEBBAcICAYCAgYJBgMAAgUHBQIBAwICAQIDBQUEAQEBBQYDAREREhEOCgcEAQIFCQwNCgcFAgEBAgIBBQUDAQABAgIBAwcLCggEAQIEBgUCAAIFCAsLDAsHAwEEAQECAgIBAAECBAYJDAoGAgIGCggFAgACBQcDAQIFAwEBAgYJBwUFBAYHBwQNDQ8REAwIBAEBAwYICggFAgECAAQDAAMCAQIDBQUEAAMHCAYFBQIBAQQHBAEAAgUHCAgKBgIBBQQCAAECAwQEBQcJDA0KBgIBBQgLCAUDAQIEBQIAAgMAAwUHCwoIBwYFAwMFCQkMDw8LBwQAAgEDBQcFAgADBAECBQIBAQIFBwgIBAAEBwUCAQEBAgEDBQMAAgEDAwQFCAYCAgYFAQIFBQYHCAkJCAgKCgcDAAMHCgsIBgMBAQMFAgADAgMHCQkHBQMCAQACAwUGCQ0PCwcDAQQCAAIFAgACBQcEBAYEAgEEBwoMCAQBAwQCAQIDAgECBAUBAgUCAQAAAwcFAQIGBAECBgkKCwwJBgQFBwoIBQEBBQgLDAkGBAIBAgUCAQMFBQUGBQIAAQIDBQQBBAcLDgsHAwEFBQMDBQECBQgIBAIDBgUFBwkNDQkFAgIEAAMFBwUCAQUCAAMCBAEDAwUIBQEDBAEBBAcLDg8NCQUBAgUICgcDAQMHCw4MCQcFAgACBAEAAQEBAwIBAwUFBAICAQIFCQ0LBwMBBQgHBwQAAwcLCAQCAQQHCQoMDw4KBgMAAgECBgYFAwAEAgIDAQQAAwcICAQAAwIBBAcJDRARDQkGAwEDBwoGAwADBwsMCQcGBgUCAAIFAwICAgAAAQACAgABAgIBBAcKCwcDAQUJCwgFAQIGCAkHAwEBBAcJDA4ODAgFAgAAAwUDAQIAAwIBAgEEAAQIDAgEAAQBAgUJDA8RDgsIBQIAAwcHBAECBQgMCQcEAgIDBQIBBAcGBgUEBAQDAgEBBAUEAQIFCAoGAgEFCQ0JBgIBBAUFBgYEAQEEBwkKCgsJBwUCAQIBAAEAAgECAQIBBAADBwsIBAADAQMHCg4RDgwJBQIAAgUGAwIBBAcKCQcEAQEBAQQEAQIFCQoICAgHBQICBAYJBgMAAgYIBgICBQkNCwcDAAABAQIEBgQBAQQGBgYHBQUFAgIBAQMCAAACAQICAQUBAgYKCAUBAwECBQkNDgwJBgQBAgUHBAEBAwYGBgUEAgEEBAEDBgIBBAcLCQcEAwMBAgYJCggFAgEDBQQBAgYKDgoHAwADAwIBAQMFAgEBAgICAwIBAQQEAwEAAQABAwICAAIGAgEFCQkFAQIDAQQIDAwJBgMBAQMGBQIBAwMDAgICAQACBAUBAgYEAQIGCQYEAQEBAQUIBwYLBwQBAAICAQQHCw0JBQIBBQcGBAIAAgQCAQABAQEAAQABAQICAAEBAQIBAAIFBwMBBQgJBgIBAgAECAoJBgMBAgQFCAUBAAABAQICAQADAQEEAgIGBQIBBQcDAQEEBQUFBQMCBwgHBQIBAQIFCQ0NCQUBAwYKCQcFAwEBAwQDAwMDAgABAQIAAQIBAQIBAgIFCAcDAAQICwcFAgEABAYHCQUBAAMHCQkGBAQEBQUFBQUCAQQBAgADBgcDAQIGAwEEBwcDAQEBAQMFCAcFAQADBwgLDQkFAQIFCQ0KCAYEAgACBAYGAgECAQAAAQABAAECAQADBgoHAwAECAwKBwUDAQICBAcEAQEDBwsMCQgIBwcHBwcGAwEFAgECBQgJBQIBBQMAAwcHAwIDAwEABAgIBQIAAwQFCAwKBgIBBQkNDgwJBwUDAQEDBQICBAEBAAEBAAABAgACBQgKBgMBBQgMDQsIBAEBAQMGAwEBAwcLCggHBQQDAwQEAgMBBQIBBAgLCwcDAQQFAQIFBgUFBgQBAAMFBgMAAgAABAgMCgYCAQUIDA8PDQoIBgQCAAIBAgYFBAEBAAEEAwECBQgLCgYCAAMGCQwNCgcDAAEBAwECAQQHCAYFAwIBAQEAAAAAAQQBAgYJDQsHBAAEBgMBAQIBAQMEAAEAAQICAQUEBAUICwsHAwADBwoLDQ8ODAkHBQIBAQMHCQUBAwIBAQECBQgLCQgHBQIBAwYJDAkGAwADAQIAAgECBgUDAQABAgQEBAQDAAIBAQQHCw4MCAQBAwYGAwEBAgIBAQIEAwEBAAEBAgMFBggICAUBAQUGCAoMDg8MCggFAwECBQkFAgIAAQIEBQcKCQYEBQcFAgEECAoHBAECBQECAQECAgMBAAEDBQYICAYFAQEBAQQHCQ0QDQkFAgIEAgEBAAIFAwICCAYEAgEDAgEAAgIEBQQDAQABAgQGCAoNEA0LCQYDAQQFAwEBAwQGBwkKCQcEAQMHBwQBAgUIBQEBBAUCAgABAQEAAgMFBQMDBgUDAgABAgQGCQsMDgwJBgIBAgECAwMEBQUGBgoHAwABBAYFAwIAAQIBAAIDAgEBAwUHCg4RDgsIBAECAgECBAYICQsNCgcEAQEECAkFAgACBAMAAAEDAgEBAgQDAwUHBQIBAgMBAAIDBAUFBwcHCAsKBwQCAQAAAAEBAQECAwUJBQIBAQQCAQABAgMCAQMFBwUEAgACBQkNDwsIBgUCAQECBQcJDA0OCwcFAQEEBwoLCAUCAQEBAgMCAQECAQEEBwcHBAIAAgUCAQMEAwEBAgMDAwUIBwUCAQMDBAMDAwMCAQECBwQBAgEBAQIDAAMGAgEFCAoJBwUDAQQHCw0KBgICAQEDBQgKDA8QDQkFAgEDBwkMDQoHBQQDAQEDBQUFAQIEBwoIBAEBAgUGAgEBAAECAgEBAQAEBgQCAQEBAQECAgEBAQICAAQCAQIAAgQFAgEFBgICBgoNDAoIBAECBgkNCQUBAgIDBgkLDRASEAwIBAECBgkMDxANCwkIBgUBAgYJBQIBAwYHBwQBAAQDAgEBAwQEBQYFBQIBBQMBAQMBAwMCAgICAwIBAQMAAQEBAgEEBAADBgYCAgYKDhANCQUCAQUIDAkFAQMGBwkMDhETFBAMCAQABAgLDhITEA4NCwgFAQMGCgcEAQEDAwMDAgEAAQICBAYFBAICBQUCAgEAAgQCAQUHBgYGBgYFAwIBAAEBAwQBAgUEBQgGAgIFCQ0RDgsHAwADBwoHBAEDBwsMDhETExQQDAgEAAMHCw8TFhQSEAwIBAADBwkIBgIAAQEBAAEBAwQEAwICAQABAQIBAQACAwUGAgEFCAoKCQUCAwYFAgIAAwYFAgEFCAgKBgMBBQkNERAMCAUBAgUIBAEBBAcLDg4PDw8QEAwIBQEDBwsPExQUEQ4KBwQAAgUFBQMCAQABAgQFBAMBAAEBAgIDBAMBAgABAAABAgMAAwcLDQkFAgIGCAYEAQMHBgIBBQkMCgYCAQUJDREODQoGAgEEBQQABAcJCgoKCwsLDAwMCAQBAwcLDw8QEA8MCAUCAQACAgEAAQIDAAMDAgEBAgMEBQYGBwcFBAECAwMDAgEEAgMHCwwJBQECBgoIAwEEBwYCAQQHCQcGAgIFCQ0OCwkIBgQBAQIDAQIFBgYGBgcHCAgICAYDAAQHCgsLDAwMCQYDAAMCAQECAwUGAwECAAEDBAUHCAgHBgUDAgEBBAcHBwQBAgYGCQoJBwQBAwcGBQMBAwcIBAEBBQUEAwMBBQkNCwgFBAMCAgEBAQEBAQICAgIDAwQEBAQFAgIFBgcHBwgICAcEAQIFBgMBBQcIBwMBAAIFBggJCgcFAwMCAAEDBAYHBgUEAgEFBwYGBQQBAQQFAwEBAAQHBwMBAQIBAQACAQUJDQkFAgEBAgECAwECAQICAgIBAQEAAAABAQEAAgIDAwQEBAQEAQEEBwcDAQQHCgcDAQIECAoLCAcEAQABAgMFBggGBAICAQMAAwMCAgIBAQIFAgECAwECBQYDAQECAgMCAQMGCQ0JBQECBAMBBAUCAQIAAgMEBQUEBAQEAwMCAgIBAQEAAAABAAECBgkIBAACBQcHBAEBBAgLCAUDAgEDBQUGCAcFAwEBAQABAQABAQECAgIBAgACBQMCAAQEAQIFBgYGAgEFCQwNCQYEBQcDAQQIBAECAwEAAQECAgMFBgcHBgYGBQUDAgECAwQBAgYKCAUCAQIFCAcFBQcKCAUCAAECBQgHBgQDAgECBAUDAgIDAgEEBgYEAAACBQgAAwEEAgAEBwkKBgICBQkMCwsJCAgFAgEECAYCAQUFBAMCAgEAAQIEBwoIBQMCAAEDBgcFAQIGCgsIBgMAAgQGCAkKCQYDAAIFBQYFAwIBAAECBQcIBwYGAwADBgcEAgECBQgLAAEBBAECBQgMCgYDAQUJCAcHCQwIBAADBgkHAwADBgcHBgUFAwIBAQUHBQIAAQIFBgkKBwQEBwoOCwgFAgEBAwUHCQcEAQIFBQQDAQABAgQFBggKDAoKBgIBBQgGAwACBQcKDgIAAgIBBAcKDAgFAgEFCQUDBAcLCAQABAgGBgUCAQUGAwIDAwMFAwEEAwIAAgUGCAoMDAoICAoMEA0KBwUEAgACBAYGAgEEAwIAAAIDBQYHCAoLDQ8OCgYDAQUIBAECBQcJCQsBAgIBAwYJDAoHAwADBgkFAQMHCwgEAAQGAwICAwADBQIBAQEABAICAQEAAgUICgsNDw8NDAwNDxIQDQsJBwQCAQECAgICAgEBAwQFBwgKCwwNDw4ODAkFAgEFBwMBAQIEBQYIAAIAAgUGCQwIBQIBBQgJBgQFCAsIBAEBAwIAAAICAAIEAwEBAgMBAAIDAQQHCg0PERMSERAQERIVExAODAoGAgECAAAAAgIDBQUICAoMDQ4QDw0LCgkGAwEBBAcEAwIBAQECBQIAAQEBAwcLCAQAAwYKDAkICAoNCgcEAgEAAAABAgIBAQIBAQEAAQMFAgAECAwQEhQWFhQUFBQWGBYUEg8LBwQCAAIBAwUGBggJCwwOEBESDwwJBwYGBAECAQIFBwcFAwECAAIFAwMCAAMHCgYDAQQIDA8NDAwNDwwJBwUEAwEAAAEBAQEBAgICAwQFBQECBQgMEBQYGhkYFxcXGBkZFhMPDAgFAQIFAQEFCQoLDQ4QERMVEQ0JBgQCAgIBAQIBBAcLCQYDAAMABwQBAQMFCAgFAQIFCQ0QEBAQDgwJCAUDAgEBAQIBAwUFBQYFAwIBBAUBAwcKDhEVGBcVFBMTExQVFhQRDQoGAwADBgICBgoNDxERERITExANCQUBAQIBAgICAQIFCQwIBQECAQcDAQQGCAgFAgADBwoOEhISEAwJBgUDAAEBAwEABAICBQgFAgEBAwMCAAMHCw8TFhUTEhAPDw8QEhMRDgwIBQECBQYCAgYHCQwNDQ0ODxANCwkGBAQFBQUDAAIBBAgMCQUCAgEHAwEEBwcFAgACBQgMEBAODg4LBwMBAAEEBQUBAQEBAgUHAwACAgEBAgIFCAwQExMRDw4NCwsLDQ4PDQsJBgMAAwcGAgECBAYICQkJCgsNCgcGBgcHBQMBAAEDAAQICQcFAgIBBgMBAwcEAQECBQgLDhANCwoKCwcDAQMCBAgEAQICBAUHBgMAAQEAAgQGCAsOERIQDQwKCQcHBwkKCwoIBgMBAQUIBQICAQEDBQYFBQcICgkFAgMDAwIAAQMDAQIFCAUDAQACAQMBAQQGAgEDBQgLDAwMCgcGBggHAwACBQcJBgMDBAQGBQMBAgEAAgUHCQsOEBAODAoIBwUEAwQGBwcIBQIBAgQHCAUBAwQCAAIEAQIDBQcIBQEBAQEBAQEEAQIFBwYCAQEDBQEBAgUHBgICBgkICAgICAcFAgMFCAUCAQUJDAkHBgIBBAEBAQIDAgQHCg0PEQ8NCgkHBQMCAQECAgMEBQIBAgUHCAUDAAMHBQIAAgIBAQIFBwQAAQEBAQEEAwEEBwkFAQIFBQIBAgQHCAYCAQUGBAQFBAUFAgEBAgYFAQIFCQ0MCgcDAAMBAgQFBgYHCQwODg0LCQcFBAIAAAIDAgEBAAEAAgUHBwUCAAIFCAgFAwEBAAEAAgMEBAMCAgMEAgEBAQUIBAEDBAIAAgUDAwQFAwADAwEAAQABAQEAAQEDAgEDBwoMDgsHAwABAQIGCQoKCw0NCwoKCAYEAgEBAgEFBgYFBAMDAwUHBwQBAAIFBwoLCAYFBAMBAAABAQIDAgICAQECAwMFBQIAAgEBAwUBAQAAAgMAAwIBAQEBAQEBAQICAQIBAwUHCQoIBQIAAgACBgoODg0LCQcGBgUCAQECAQIABAgKCQgHBwcICQUCAQMFCAoNDgwKCQcDAQQBAQIBAQECAgIEBQUEAgEAAQECBAQCAgMEAwEBAQUCAQICAQEBAAMCAQIBAQACBAYGCAQAAgUEBQcLDgwJBwUEAgICAAIEAwEBAQQIDA0MCwsLDAgEAQIGCAsNEBEPDAgFAgEEBAIBAQECBAQDAgIBAQECAgEDBQUBAQYGBAQDAAEFBQIAAAEAAgECBQECBQMCAQECAgUEAQADBggICQoJBgQCAQECAAMFBAIAAgQGCQ0QEA8PDwsHAwAEBwsOEBMTDwsHAwACBQgGBAMCAQEAAQICAgMEBAADAwIBAAMFAgEAAgICAgICAwECAwUBAQMCAgUDAQICAAECBQUBAQMEBAUGBgMBAQIEBQEAAwEBAgUHCQwPEhMTEg4KBwMBBQgMDg8REw8LBwMBAgYJCQgHBQQDAgICAQEBBAQBAQABAQIFAgABAAABAAECAQEAAgYHBAIBAgEFBQMAAwMCAAIDAgIAAAECAgIBAQQGCAcDAgEBAwUICg0PERQXFhIOCgYCAQUHCQoMDhEPCwgFAgEEBwsLCgkIBgYGBgUEAAABAAECAgEDBwIDBAQEAwEEBQUEBAUHCQcDAQEBAwMDAAEDAgEBAQECAwQDAgEBAgQHCQcEAgECBAYJCw4QEhQXGhYSDgoGAwECBAUGCAsOEQ0KBwQBAwcLDw4NCwoKCgoIBAADAwMEAwECBgkGBggICAQAAQUICAgICgwJBgQCAQAAAwECAAEBAQQFBQYHBgUBAgUHCQoGAgEDBggJDA4RExUXGhoXEw8MCQYDAQECAwUJDQ8MCQYEAQIGCg4SEA8ODg4MCAUCAAIFBAECBQgICQgICQgFAgEECAwMDA0ODAkHBQECAgABBAMCAgUGCQkKCwgFAQIGCgwKBgIAAgMGCg4RFBYZGx0cGBURDgwJBgQCAgEFCQ0OCgYDAgECBgoOEhQTEhIRDgoHBQIBBAIBBAcHBQUEBAUEAwACBQkNEBAREQ8MCgcEBAUEAQEEBgYICQwNDAgFAgADBwsKCAcEAwICBgoOEhUZHB4cGRgXFBEODAkHBgIBBQkNDAgFAgECBAcKDhIVFxYWExANCgcDAQMAAgUHBAECAQICAQABBQgLDhIUFRQSDwwKCAgIBwQBAQIDBgkNDQkGAwACBQgLCAUDAQABAgYJDRAUGBsbGBYUExMREA4KBwQBAgUJDAkGAwABBAcJCw0QExYaGRYTDwsHAwECAQUGBAIBAAEBAAIEBAcKDREUFxkYFRIPDQwMDAkHBAIBAQUHCwoHBAECBQgLCwcDAQECAgIEBwsPExcbGRUTEQ8PDgwLCAUCAQQHCwoHAwEBBAQGBwgKDREVGBoXEw8LBwMAAQIEAwEBAwQDAwMFBwgKDA8TFhkcGxgVEhEQEA8MCgcFAwACBggHBQIBBAcKDQsIBQQDAQEBAwcLDxMXGhYTEA0LCwsIBwYDAAMGCQ0KBgIAAgABAwMFCAwPEhUYFxMPCwcDAAABAAACBAYIBwcHCAsMDQ8SFRgcHx0aGBYUFBQSDw0LCAQBAgUFAwIAAwYJDQoHBQUFAgABAQUICw8TFxkVEQ0KCAcHBQMDAgIFCAwOCgcEAgIDAQEABAgKDA8SFhYSDwsHAwABAgQEBQUEBQYHCAkLDQ8RFBYZGx4gHhsaGBgYFRIPDAgEAAIBAQABAgUIDA0JBQIBAQECAgMGCg0RFBgXFBAMCAUDBAIAAAECBQkMEAwJBwYGBgQBAQQFBwoNERQWEg4KBgIBAwUGCAcDAQECBAUGBwkMDhETFRgaHB4eGxoYFhIPDAkHAwEBAwMDBQUICwwNCQUBAAMDBQYHCQwPExYUExEPDAgEAAEAAgQCAQMHCg4PDAoKCggEAQABAQQIDBAUFhIOCgYCAAEBAwcHBAMCAQABAgQGCQsNEBIVGBkaGhgWFBMRDQoHBAEBBQYHBwgJBwcICwoHBAEBAwcKCwwOERQSERAODAkGBAABAwUIBQECBQkNEBAOCwgFAwIBAAEECAsOEhMRDgoHBQIBAQMHCQcHBQQDAgEBAwUICg0PEhQVFhcVEhEQDQsIBAEBBAcKCwsLBwQDBQkMCQYCAQMHCw4QEhAQDw0MCggHBAEBBAcIBQQDAQQIDBASDgoGAgACAgMDAwUJDQ4QDwsIBQIAAQIEBwsLCwkIBwYEAgECBQcKDA8QERITEg8NDAoIBQIBBAcJDA8NCQYCAQUJDQoGAgADBgoOEA4NDAsJCAcFAwEBBAcHBAIAAAAECAwQEg4KBgIAAQEBAQEFBwkKDQ4KBgIBAQIFBwkLDg8NDAsJBwUCAAIEBwkLDA0ODw4MCggHBQIBAgUJDA8PDAgFAQIFBwkJBwQCAgYKDg0LCQgHBgQDAgABAwcIBAEBAgIBBQgMEBIOCwcFAwMDAwACAwQFBwoOCgYCAAIEBAQGCAsOCgoMDQoIBQMBAQQGCAgJCgsLCQcEAwIBAgUHCw4QDgsHAwAAAwQFBQUBAQIGCgwJBwUEBAMBAAEDBQYJBgIBBAUCAgUJDREUEA0KCAcHBwQCAQABAgUJDQsHBAEBAAABAgYICwYHCg0NCwgGBAEBAwQFBgcHCAUEAQABAgUICg0PDAoIBwMAAQECAQICAAMGCAsJBgQCAQABAgQFBggJBgQBAgUGAgEFCQ0QFBMQDQwLCwoHBQQCAQEFCQ0NCQYEAwQEAQIEBQgCBAgMEA4MCQcEAgEAAQIDBAQCAQEDBQUICw0QDQoHBQQFAgEAAQEAAAIFCAkHBQMBAQIEBAUHCAkIBgMBAQMHBwMBBAcLDhASExEQDwwIBQIBAQMFBwoMDAwJBwcIBQEAAAQIAAQIDBARDwwJBwUEAwIBAQAAAQIEBggJCw4REAwIBAIAAwIBAwIBAAECBgcGBAIBAgQGCAgJBwcGBAMBAgQGCQcEAQMGCQsNDxETEw8LBwQAAgQGCAgICAgKDQsLCgcEBAQFCAMFCAwQFBIPDQoJCAcGBQQCAQIFCAkMDQ4REw8LBwMAAQEDAQIFBAMDBAUDAwEBAgUHBgYGBgQDAwEAAgQHBgUEAgEBBAUHCQsOEBMPCwcDAAABBAcFBAQFBwsNDwwKCAgICAsHCAoNERUVEhAODQwLCgkGAwADBQYGCAsMDg8PCwcDAQEAAgIBAwYFAgICAQECBAYIBQMCAgMBAQEBBAUEBAQBAQECAQECBAYICw4RDwwIBQQCAQQDAgAAAgYHCQwMDQwMDAwOCwsNEBMVExEPDQwMCwsIBQICAQECAwUHCAsMCwsJBgUDAQIAAQEEAgABAgMFBQcGBQIAAgEBAgQFBQUCAQACAAEEBQMCAQECBQgMDhEOCwgGAgAAAAECAQMDBAcICAkKDA8QEQ8PERMUEhAODAoICAcHBgMAAwMCAgACBAUHCAcHCAkJBQEBAgMDAQEDBQUGBwUDAgIBAgECAQQDAgICAAEBAQIFBwkHBgQCAAMGCQwPEA4LBwUEBAQDAQEBAAMEBAQFBwoLDA0PDxETEQ4NCwgGBQQEAwIBAQUHBgUCAQACBAQDAwUHBwUCAgEAAQEDBgMCAgMCAAABAgIBAgIFAgABAAABAQEDBAUICwkHBQIBAwYKDQ8PDQoICAgGAgABAgEAAAABAQQGCAgKCwsNDw4LCQcFAwEAAAEBAgMGCgoIBgQCAQABAAACBQQBAgABAgMFBwQBAgABAQMEAwQBAQECBQUCAQEBAAIFBAADBwsNCgcEAQEECAoLCwsJBwUFBAQDAgIBAAEBAQECAgQFCAcICgwLCAUEAgACAwQEBQYGCQwNCwkIBQQDAwMBAQIBAAABAQEAAwUEAAIEAwQGCAcEAQMAAwEBAQACAQIBAQIBAwYJDAgEAQABAgYHBwgHBQQCAQABAQABAgIAAQEBAgEBAwcDBQcJCQYCAQECBQcICAkJCgwOEQ8NCwkIBwYCAQEBAgMAAAIEAQEDAgEBBQcICgwIBAECAQMBAQEAAAEBAgICAQEECAsHAwADAgECAwMEBAIBAQIDAwMEAwEBAgUFAwEAAQEFAQEEBwYDAQIEBggKDAwNDQ4PERMSEQ4NDAoGAgEBAgADAwIAAwQCAgACAwYKCw0NCQUCAQEBAQIBAAEBBAYFAwIBBAgKBwMAAwQCAQEBAQEBAgQFAwMEBwMBBAUICQYFAgIDBQMBAQMCAQEEBwkLDhAPDQwMDA4QExQSEQ4LBwUFBQIBAQIEAQMFAwAABAcJDA8NDAkGAwABAgEBAgMBAgUFAgACAwYGBgUCAQQHBgUFBAIBBAYIBQEBAQUEAQEFBgkJBwYGBggDAgEAAQIDBgkNDxEODAkICAgKDRATFhQQDQoJCQYDAgIBAwAABAUDAwUIDA4MCggHBAECAQIAAwUGBQUFAgECBQYFAgICAAMFCQoJCQcEAAMHCQUBAAEBAQABAQMHCwsKCgoMAAECAwUGBwkMDxIODAkGBAQFBwoNERISEhAODQwJBgMAAgEBAgUIBwcICg0OCgcEAwIBAQICAAQGCAkIBAECAwMFBAEBAQIFCAgJCQkIBQECBgkFAQACAgMDAgEDBwgICg0ODwQFBQcICQsMDhEQDAkGAwEAAgUICw0PDg4NDQwMCwgFBAIAAgMGCgsLCw0QDgoGAgAAAAEBAgECAgUJCAQBAQEBBQUCAQACBAQEBQUGCQUCAQUHBwQEBQYHBQEBAgMEBQgKDA8ICAkLDA0OEBEPDgoHAwEBAwECBQgKCwoKCQkICAgGBgcFBAUHCQwPDw8REg4KBgICAgIBAAIBAQEFCQoHBQUBAgEDAAMDAQEAAQIBBAgHAwECBAcHBwcHBwUDAgEBAAMFBwoNDAwNDg8REA8ODAoIBQIBBAUCAQIFBwgGBgYFBQQEAwIFBwgICwwOERMTFBIPCwgGBAEBAQABAQICBQkMCgkFAgECAQEEAwECBAEBAwUICQYDAQEDAwMDBAMDAwUFAQABAgQHCxAQERIQDgwLCwgHBQQAAwYHBQIBAgMEAgICAQEAAQEBAQQEBgkNERQXFxgUEQ0KBwQAAgEBAQQFBQcLDg0KBwUFAwABBQYFBgYDAQQICgwJBgQBAQABAQAAAQACBAIBAQACBgoUFBURDgsICAcFAwIAAQQICggFAwEAAQIBAgICAgEBAwAAAQUJDREVGRsYFBAMCAUCAAEBAQAECAkKDRAQDQsJCAUEBAYJCQYDAQEFBQcLDAkHBAMDBQQEBAUDAQECAgACAwUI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AAIEBgkMDhEVFRQSEA4NCwcFAgADBQgLCwcFAgACAwMFBwYGBwkKCwoJCAYEAAIFBQIAAgUHBQMDAgABAQECBggICAcFBQIBAQABBQUEBAMCAgIDAgMFCAgHBQMCAAMHCgsLCwAEBwkMDhEUExIQDwwKCQgFAgECBQgLDQkFAgECBQcHCAsJCAYGBgcGBQQCAQABAgIBAgUICQUBAQICAQECAgYEBAUFAQIBAgQDAAIDAAAAAQIBAQEBAwQEAwMAAQIDBQYHBwcABAgMDxESEQ8ODQsJBwUEAgACBQgLDgwIBAECBQgKCwoHBgQCAgIDAgIBAQIDAAIBAgUICwkGAgABAQEDAwMEAQACAgEBAQMGBQIBAQIEBAUFAwIBAQABAAABAAEAAAIDAwMDAAQIDBARDg0LCgkIBgQCAQACAwYICgsIBgMABAgJCQkIBQIBAQIBAQECAgQDAQEDAAMHCQoLCAUCAQABAQEBAQACAQEDBQUHCQgFBQUFBwYDAQACAgUDAwQCAQEBAwMCAQEBAAAECAwQDgsJCAYFBAIBAQICAQECBQcIBQMBAQUFBQUFBgMAAgQFBQUFBQQDAQEEAgEEBQYGBwcHBQQCAAMBBAMDBQQEBgkJCgwLCQkJCQYEAQEDBAQCAQEAAQEBAQIGBQUFBQMABAgMDgsIBQQDAgEBAgQGBgUCAAIDBQUBAgQCAQIBAgIBAQMEBQYFAwIAAQEEAwEAAQECAwMDBAUGBQIBAQUHBwgICAoMDQ0PDg0KCAYDAQECAQAAAQIDAwEBAQEEBwkJCQgGAAQIDAsIBQIBAQIDBAUHCgoHBQMBAAECAwMCAQICAgIBAAEAAQIDAgEBAgQFBQECBAMCAgEBAQABAwYFBQUHCQoKCgoMDQ4PDgwKBwUDAQEBAgMDBAQFAgACAwADBwkLDQ0MCgAECAkHBQIAAgQFBggJCwwLCwgGBAMCAQEABAQGBgYGBAEAAQEAAAICBQYIBwQAAwcHBgUFBQQDAgEDBAUFBQUGBgYGCAkLDAsIBwUCAAECBAYGBwgHBQECAQAAAwQGCAkKDQ4BBAgGBAIAAgUHCAkLDQsIBwcJCQgHBgUCAQQGCAoKCQYEBAMCAwADBggKCQYDAQQHCAoJCQkIBwQBAAECAgECAgICAwUFBwgHBQMCAQMFBgcIBwcGBAMDAQEDAQABAgQFBwoNAgQFAgEBAQADBAUGCAkJBQMEBQcJCgoGAwACAwUIDAwJCAcGBQEBBQgKBwUDAQECBAUGCAoHBQMDBAQDAgICAgEBAgABAgMEBAIAAQMGCAkHBQQDAgEBAQABAwUEAgEBAgUICQACAgACBAUCAAABAwQFBgUBAQIEBgYHCAUBAQADBwsNDQwLCQUDBAcKBwQCAQECAQACAwUHBQIAAQABAgMEBAMBAwUDAgEAAAEAAAIEBQYGBAIAAQECBAQDAQEFBwUEAwECBAYCAQADBQcHBQQDAgABAgMDAwIBAQICAwUHBAQBAwUICg0QDgsIBwcJCAUBAQIFBgQDAgACAwQBAwQEAgEBAQEBAgUIBwYFAwEBAwIAAQICAgEBAwQFBQcIBgMAAgQHCAUCAQECBQECBQgLCggIBwUEAgIBAQEBAQICAQECBAYFAgECBQcKDRAODAsLCwcDAQMGCAkIBgMCAAABAQIDBQUFBAIBBAUHBwYFAwEBBQcFBAICAgACBAYICQkKCQgFAwECBQgIBQQCAQIBAwcICAgICQoIBwYFBQUFBQUFBgUCAQEDBAUCAAIFBwoNEA8PDwsHAwACBQgLCwcDAgIEAgEBAAEBAgMEAAQGBAMCAgEBAwYGBgUCAQADBQcJDAsIBwYFBAQDAAMHCwkHBQQAAgUEBAQEBQUGCAoKCQkJCQkJCQgHBQQCAAECAwMAAgUHCw4REw8MCAUCAQMHCwwJBgYGBwUCAQECAgEAAAEBAgEBAQIDBQUDAgICAQIDBQgKDAkHBQMCAQAAAQEDBgkKCwkHAwQBAAAAAAECAgUHCQwNDQ0NCwcFAwIBAgMDAQABAgECBQkMDQ8QDgsIBQQFCAsODAoKCgoIBQQCAAIFBAMDAgACBAMDAgIBAAECAgIEBwgJCQgGBAIAAQIDBAQCAgUFBgcGBgUCAQMEBAMDAgEBBAYICgwNDgoGAgABAQIBAAEBAgEBAQUGCAoLDA4OCwkICAoNEQ8ODg4NCwkHBQMDBggHBwMBAAAAAQECAgMFBgYGBwgGBQUEAwEBAgUGBwgGAgEBAQIDAgIFAQMGCAgHBgUDAQEDBQYICQoKBgIBAQIEBQQDAgEBAQABAwUGBwgKDA4NDAwNEBMTEhISEQ4NCwgHBwkMCwcDAAMEBAUFBgYHCAkKCggFAgIBAQACBAYICgsLBwMAAAIBAAECAgEDBwsMCwoJBwQCAAIDBAYHBgYEAQIBAgUHBwYFBQQDAgABAwQFBwkLDQ8QERMUFBISEhISEA4MCwsMDgwIBQIBBAcICQoKCwwNDgoHAwACAgMEBQcJCw0ODAgFAgIAAgMCAgICBQgLDw8ODAkHBQMCAAECAwICAwIAAgAEBQUHBQQEBgUDAgEAAgQFBwkMDhAQEBAODg4ODg8QEA8PEBENCgcEAQIGCg0NDg8QEAwIBQIBBQYHCAgKDQ8REQ4KBgMBAwEBBQYGBgcKDRETEg8NCggGBQQCAQABAgEBAgEBAQEBBQIAAQIEBQUEAwEBAgQGCQsMDAwMCwoKCgoLDA0OEBITEAwJBgICBgoOERISExAMCAQAAgYKCwsMDhASFBMPCwgEAQIBAgUJCgoLDRATFhUSEA0MCgcFAwECBQUFBQMAAwMDAAMBAgIBAQIEBwYEAgEBAwYHCAgICAcGBgYGBwgJCgwOERIOCgcEBAcKDhIWFhQQDAgFBAUICw8PEBETFhgUEA0JBgIAAQMHCQ4ODhATFRgYFRMQDAgEAgECBAcJCQgFAQEDBQIAAQQFBAIBAgYKCAYEAgECBAQEBAQEAgICAgQFBgcJDA8TEAwKCAgKDBATFxkVEQ4LCAgICw4RExQVFxkZFRIPCwgFAgEBBAcSEhIUFhgbGxgUEAwIBAICBQcJDQ0KBwQCAQUFBAUHCQYCAAIGCgsJBwQCAQAAAAABAAECAgEAAQIDBgoOEhIPDQwMDQ8SFRkaFxQQDgwMDA4QExYYGRocGxcUEQ4LCAUDAQEF", "lines": [[-5.6, 3.7, -5.6, 3.9], [34.4, 120.3, 34.6, 120.2], [34.8, 117.9, 35.9, 118.3], [35.2, 117.4, 35.6, 118.0], [35.0, 120.8, 33.9, 121.0, 35.0, 121.2], [36.1, 120.9, 36.4, 120.3, 35.8, 120.2], [36.8, 120.0, 36.5, 120.6], [104.6, 149.0, 105.3, 148.0, 104.7, 145.2], [3.0, 92.2, -0.7, 88.9, -2.1, 88.8, -2.6, 88.0], [62.6, -3.9, 60.7, -6.5, 60.5, -8.7, 62.5, -12.2, 62.6, -14.2, 63.6, -15.1, 63.4, -17.3, 64.4, -18.9, 67.3, -18.8, 67.3, -20.6, 69.2, -21.3, 67.6, -22.7], [-4.1, 0.8, -4.0, -0.4], [67.5, 48.5, 66.4, 47.7], [16.1, 81.1, 17.2, 83.0], [-3.7, 72.3, -5.0, 71.7, -6.7, 66.0], [-2.6, 88.0, -2.2, 85.5], [68.9, 46.0, 71.3, 43.0, 72.7, 42.6, 73.9, 41.2, 79.8, 39.0, 81.0, 37.2], [5.9, 25.5, 1.1, 19.7, -3.5, 11.6, -2.5, 9.1, -3.1, 5.9], [4.2, 29.0, 0.8, 36.1], [-11.3, 90.1, -9.5, 90.0], [20.9, 11.4, 19.5, 11.5, 18.4, 9.4, 15.3, 9.1, 15.2, 7.2, 13.0, 4.6], [48.5, 1.3, 48.0, -0.3, 49.7, -2.4, 49.8, -3.9, 51.8, -6.2, 54.1, -7.6, 54.8, -5.4], [119.4, 85.7, 117.7, 87.3, 114.4, 88.4, 108.3, 94.5], [55.3, 37.5, 57.8, 39.7, 58.2, 42.1, 60.2, 44.3, 66.4, 47.7], [5.6, 62.0, 3.6, 59.3, 1.2, 59.0, -0.7, 59.9, -2.4, 58.0, 2.2, 54.7, 2.0, 51.8, 4.4, 49.7, 0.5, 48.9], [104.7, 145.2, 105.7, 144.0, 108.7, 144.4, 110.5, 143.6, 120.5, 145.6], [87.6, 42.3, 86.0, 37.9, 83.9, 37.2, 81.7, 37.3, 81.3, 36.7], [38.6, 48.1, 39.0, 46.2, 38.6, 45.0, 34.5, 43.5, 30.9, 43.0], [25.1, 39.6, 29.7, 47.9, 32.8, 49.9], [44.5, 13.7, 44.4, 13.8], [15.7, 21.0, 18.9, 21.7, 29.5, 29.1], [27.1, 38.4, 28.3, 36.1, 28.7, 33.7, 30.6, 33.3, 35.7, 29.4, 39.7, 27.8, 40.6, 26.6], [109.8, 38.5, 111.8, 40.4], [84.5, 61.4, 88.9, 60.7, 93.4, 59.0, 94.7, 55.6, 97.7, 53.5, 97.3, 50.9, 95.4, 48.0], [77.9, 58.0, 77.8, 57.9], [90.7, 41.7, 88.7, 45.5], [3.6, 5.2, 8.6, 13.5, 7.5, 21.8, 5.9, 25.5], [-3.8, 72.3, -8.8, 72.8], [54.0, 32.6, 55.2, 30.9], [4.2, 29.0, -4.2, 27.0], [55.2, 30.9, 58.0, 31.9, 61.7, 31.5], [75.6, 22.7, 77.0, 23.1, 77.9, 24.7, 77.8, 27.2, 76.3, 30.2], [111.8, 40.4, 114.7, 42.5, 116.3, 47.1, 117.8, 52.7, 116.3, 57.5, 117.8, 59.4, 118.0, 62.7, 115.1, 65.2, 111.0, 66.5, 107.2, 69.5, 105.4, 70.3, 105.1, 69.9], [87.0, 1.1, 87.4, 2.1, 89.2, 3.7], [104.2, 34.7, 100.8, 33.9, 96.7, 31.6, 90.0, 30.8], [16.0, 29.9, 20.6, 32.4, 23.3, 38.8, 25.1, 39.6], [25.2, 49.1, 23.5, 49.0, 22.1, 46.7, 23.6, 39.1], [33.4, 46.8, 32.7, 46.9], [28.0, -11.1, 27.3, -9.2, 23.8, -8.4], [28.0, -11.1, 30.9, -8.4], [44.5, 13.7, 47.3, 16.9, 47.9, 23.7], [67.7, 53.5, 66.9, 56.6, 63.8, 59.0, 62.9, 62.2, 62.7, 63.3, 64.1, 64.8, 66.9, 66.1, 64.5, 71.7], [68.4, 47.9, 67.7, 48.4], [104.4, 34.7, 104.4, 34.8], [45.3, 62.3, 43.7, 60.7], [81.5, 36.3, 79.2, 36.8, 77.6, 35.6, 75.5, 36.3], [-13.7, 100.9, -13.8, 97.7, -11.2, 92.2, -9.5, 90.0], [-9.5, 90.0, -8.0, 88.4, -5.3, 87.6], [51.0, 42.2, 52.1, 41.9, 55.3, 37.5], [-4.0, -0.4, -5.7, -2.7, -8.2, -3.1, -9.3, -2.5, -8.2, -0.3, -9.6, -0.1, -10.9, 1.0, -13.6, -0.6, -15.9, -0.3], [93.7, 98.7, 94.7, 99.7, 94.5, 98.7, 96.6, 97.3], [108.3, 94.5, 106.7, 95.0, 104.4, 97.0], [39.1, 15.8, 36.6, 15.3, 35.0, 16.0, 34.2, 16.6, 34.5, 18.8, 33.3, 19.3, 31.3, 16.0, 31.2, 13.0, 28.0, 12.8, 25.0, 14.0, 24.7, 14.9], [29.5, 29.1, 31.0, 32.9], [12.9, 31.6, 8.5, 30.3], [-38.1, 5.1, -37.2, 3.7, -34.7, 3.9, -33.2, 3.1, -32.4, 1.8, -30.3, 1.8, -22.4, 4.2, -20.9, 6.5, -18.7, 6.5, -17.0, 5.4, -15.0, 7.3, -11.9, 8.5], [26.5, 5.6, 30.1, 7.7, 31.4, 7.1, 39.1, 8.5, 42.8, 11.6], [50.3, 5.5, 47.2, 2.3, 47.0, 0.2, 48.5, 1.3], [86.6, -2.6, 89.0, -2.1, 92.2, -4.6, 93.7, -4.2, 94.5, -3.0], [95.9, 24.7, 99.6, 23.5], [85.3, -4.5, 85.3, -4.4], [113.6, 12.0, 111.1, 8.4, 110.2, 5.2, 111.3, -2.6], [-6.6, -0.8, -8.2, -0.4], [-9.3, -2.8, -12.5, -4.6], [-4.1, 0.8, -5.1, -0.1], [-4.0, -0.4, -3.7, -2.5, -4.7, -7.9, -2.9, -10.1, -3.3, -12.1, -2.2, -13.0], [-5.8, 2.7, -4.1, 0.8], [-5.8, 2.7, -6.3, 3.3], [-4.1, 0.8, -3.5, 2.1], [-5.0, 1.8, -3.5, 2.1], [-3.5, 2.1, -3.1, 2.6, -3.8, 2.9, -3.5, 2.1], [-2.9, 1.5, 0.8, 2.1, 3.6, -0.1, 6.7, -1.1, 8.0, -2.8], [-5.7, 4.7, -6.4, 5.1], [-5.4, 4.5, -5.2, 4.5], [-5.0, 4.4, -4.6, 4.1], [-5.6, 4.0, -5.4, 4.6], [-5.4, 4.6, -5.3, 4.6], [-0.6, 3.2, -1.9, 2.7, -2.9, 1.5], [0.6, 28.1, -1.4, 23.8, -7.3, 17.8, -7.9, 15.7, -9.6, 13.5, -10.5, 8.6], [-11.9, 8.5, -11.8, 8.5], [-11.8, 8.5, -11.0, 8.4], [-6.4, 5.1, -6.4, 5.3], [-7.2, 5.1, -7.4, 4.7], [-8.5, 5.7, -8.6, 5.6], [-10.3, 4.4, -8.0, 5.1], [-3.4, 3.9, -3.1, 3.8], [-3.7, 3.5, -4.2, 3.4], [-3.1, 5.9, -3.2, 4.7], [17.2, 82.5, 17.5, 81.1], [44.3, 14.3, 42.7, 17.8, 42.8, 19.7, 42.1, 21.7], [31.7, 23.6, 31.7, 25.2, 34.1, 26.2, 34.8, 30.1], [27.3, 52.1, 26.7, 51.0, 27.6, 49.1], [27.6, 49.1, 27.3, 48.4, 25.6, 48.0, 27.4, 47.7, 27.3, 48.4], [30.7, 91.5, 32.7, 91.4, 32.5, 92.5, 33.6, 92.9, 34.2, 94.1, 35.4, 93.4, 35.4, 90.5, 34.0, 89.5], [33.3, 88.1, 33.1, 89.3], [33.2, 88.3, 33.9, 88.6], [33.4, 87.9, 28.6, 89.6, 27.7, 89.0], [67.5, 49.8, 67.6, 49.8], [34.3, 47.5, 37.1, 49.2], [27.7, 40.4, 27.1, 38.4], [42.4, 23.6, 44.7, 21.0, 44.8, 17.7], [-2.1, 53.7, -1.3, 51.1, -3.4, 49.4, 0.2, 44.9, -1.2, 42.4, -0.7, 40.9, -2.1, 40.9, -3.0, 40.1], [5.7, 55.7, 9.3, 51.5, 11.8, 45.6, 11.8, 42.4, 13.0, 40.8, 12.9, 31.6], [5.6, 62.0, 5.5, 63.0], [25.2, 49.1, 32.8, 49.9], [16.0, 29.9, 12.9, 31.6], [-3.7, 39.9, -5.5, 41.1, -7.4, 41.3, -7.7, 43.0, -9.3, 43.2, -9.1, 44.5, -10.0, 45.4, -13.7, 43.9, -14.8, 47.8, -16.8, 45.9, -18.1, 46.9, -18.8, 46.5, -20.0, 46.9, -22.9, 45.4, -23.1, 44.6, -26.7, 43.9], [40.5, 23.3, 40.7, 23.3], [37.0, 28.8, 36.7, 27.4], [42.0, 47.0, 41.4, 51.7, 39.6, 53.0], [34.2, 55.9, 33.2, 56.6, 32.3, 56.3, 32.4, 59.1, 29.9, 57.4, 30.2, 59.2, 29.2, 60.5, 32.1, 63.1], [34.2, 55.9, 35.0, 53.5], [35.0, 53.5, 36.4, 51.9, 38.1, 51.5], [38.1, 54.4, 34.2, 55.9], [36.6, 64.2, 32.1, 63.1, 28.8, 63.9, 28.1, 64.8, 26.8, 64.4, 26.4, 65.7, 23.5, 64.0, 22.9, 66.0], [23.2, 64.2, 23.3, 63.3, 21.9, 61.6], [22.4, 62.0, 21.8, 61.8], [28.8, 63.9, 20.6, 59.1], [57.5, 39.3, 63.6, 36.9], [44.4, 13.8, 44.3, 14.0], [35.2, 54.1, 36.7, 53.6], [66.1, 76.1, 64.1, 76.2, 59.6, 81.1, 56.8, 82.8, 54.4, 83.2, 52.9, 85.3, 52.1, 88.0, 52.5, 93.4, 50.5, 97.3, 50.3, 99.3, 50.7, 101.6, 54.4, 104.3], [-5.3, 87.6, -3.8, 86.6, -4.0, 88.8, -2.6, 88.0], [-13.7, 100.9, -10.2, 105.5, -14.8, 104.7, -13.3, 107.8, -15.8, 107.2, -17.9, 105.5, -17.0, 109.0, -17.5, 109.5, -21.2, 107.1], [63.3, 24.0, 61.8, 26.0, 60.9, 28.7], [57.9, 14.0, 54.2, 10.2, 51.5, 8.6], [86.1, -4.4, 86.0, -4.5], [86.5, -3.8, 86.1, -3.6], [45.0, -13.1, 45.6, -12.4, 45.4, -11.7, 42.2, -10.8, 41.5, -9.9, 43.6, -9.0, 42.1, -7.4, 42.2, -6.5], [7.7, -20.6, 10.8, -20.2, 12.5, -15.4, 14.8, -12.0, 13.0, -4.1, 13.7, -1.8, 17.1, -0.4, 23.3, 0.1, 24.8, 0.8, 25.2, 1.7], [-8.0, 5.1, -5.7, 3.9], [-2.0, 47.5, -0.9, 47.6], [-0.1, 45.4, 0.8, 45.4, 0.2, 44.9], [36.7, 27.4, 36.9, 27.2], [33.3, 23.7, 32.5, 24.7, 34.2, 25.2], [78.6, 90.7, 83.1, 88.3, 86.1, 88.4, 92.1, 86.9, 93.5, 87.7], [35.9, 129.0, 40.7, 128.7, 44.7, 127.2], [54.8, -8.3, 54.8, -5.4], [89.9, 31.3, 90.0, 30.9], [90.0, 30.8, 91.4, 29.7, 94.6, 29.1], [26.5, 5.0, 25.8, 5.7], [55.4, 103.3, 54.4, 104.3], [54.0, 32.6, 55.5, 33.9, 55.3, 37.5], [51.4, 85.3, 51.5, 87.1, 52.0, 87.4, 52.5, 86.8], [51.9, 97.2, 52.1, 95.0], [86.6, -2.6, 82.3, -2.3, 81.1, -3.6, 79.9, -3.7, 80.1, -1.3, 75.8, -2.0, 75.5, -0.4, 72.4, 1.2], [72.4, 1.2, 70.9, 1.1, 71.3, -0.9, 69.4, -0.9, 68.7, 1.5, 67.2, 1.1, 67.2, -0.4, 66.6, -0.6, 65.6, 0.2, 63.6, 0.3, 59.5, 2.0, 59.2, 2.6, 56.0, 4.0, 51.8, 3.1, 48.5, 1.3], [87.2, -4.1, 86.6, -2.6], [85.5, -4.2, 85.5, -4.1], [84.7, -13.3, 86.1, -10.8, 85.4, -4.6], [84.7, -13.3, 82.4, -9.4, 81.1, -3.6], [75.6, 22.7, 77.9, 22.1, 79.1, 22.6, 80.5, 24.8, 80.7, 26.7, 79.0, 28.8, 73.0, 31.7, 72.7, 32.8, 73.6, 33.5, 77.7, 32.5, 81.6, 33.0, 81.5, 36.3], [99.2, 27.1, 99.6, 23.5], [97.8, 28.5, 99.1, 28.6], [82.1, 36.1, 85.5, 34.1], [85.4, -4.6, 85.3, -4.5], [104.5, 35.3, 106.5, 35.6, 108.1, 37.3], [72.4, 3.7, 72.2, 3.5], [72.4, 3.7, 72.9, 3.2], [41.9, 69.1, 43.0, 68.9], [20.9, 11.4, 17.2, 13.9, 14.5, 17.0, 14.2, 18.4, 15.3, 21.6, 14.4, 24.8, 16.0, 29.9], [-10.5, 8.6, -14.2, 6.5, -15.5, 4.8, -16.7, 1.9, -15.9, -0.3], [25.8, 5.7, 20.9, 11.4], [-0.7, 41.1, 0.2, 40.8], [33.3, 23.7, 31.2, 22.3, 30.1, 23.1], [90.0, 30.8, 88.8, 29.8, 87.9, 25.3, 84.4, 18.4, 77.8, 12.8, 74.4, 9.1, 72.4, 3.7], [111.5, 17.2, 110.3, 16.8, 110.0, 15.3, 109.0, 15.2, 109.3, 14.7], [42.4, 23.6, 42.4, 24.9, 40.6, 26.6], [23.5, 40.6, 20.5, 41.0, 19.3, 42.2], [-3.2, 72.5, -1.2, 71.6, -0.8, 70.5, -1.9, 69.9, -1.4, 69.4, 2.8, 69.3, 5.9, 67.7, 7.0, 65.9, 6.1, 65.3, 5.5, 63.0], [89.1, 92.3, 84.5, 92.9, 85.6, 92.0, 84.3, 91.0, 85.2, 90.9, 85.8, 91.6], [72.4, 46.5, 72.0, 46.7], [84.8, 42.1, 84.8, 41.0], [84.5, 61.4, 89.9, 62.3, 90.5, 64.7, 92.0, 65.9, 92.3, 67.1, 92.1, 71.8], [98.9, 68.2, 100.3, 68.0, 101.4, 69.4, 105.2, 70.3], [98.2, 61.0, 93.9, 67.7, 92.1, 71.8], [92.5, 71.3, 94.3, 70.1, 97.1, 69.5, 98.9, 68.2], [108.1, 68.7, 108.7, 69.1], [98.9, 68.2, 102.4, 65.0, 108.8, 62.7], [108.8, 62.7, 110.5, 60.1, 110.9, 56.3, 113.1, 53.7, 115.5, 54.3, 116.2, 53.6, 115.8, 50.9, 116.4, 47.8], [113.0, 66.0, 112.1, 67.3, 112.3, 68.7, 116.1, 70.9], [102.2, 46.5, 102.6, 47.3, 102.0, 48.3, 99.6, 49.8, 95.4, 48.0], [109.8, 38.5, 106.3, 36.2, 103.5, 36.1, 102.6, 39.1, 99.3, 40.3, 94.2, 45.2, 95.2, 43.5, 94.4, 41.4, 86.2, 42.5, 83.2, 41.7, 78.8, 44.2, 68.4, 47.9], [111.8, 40.4, 110.3, 44.0, 108.3, 45.5, 106.3, 50.6, 104.0, 52.7, 100.2, 59.0, 98.2, 61.0], [63.2, 83.4, 62.4, 85.7, 59.2, 86.3], [50.4, 98.5, 51.9, 97.2, 53.1, 97.7, 53.0, 98.6, 52.0, 99.3], [53.1, 97.7, 53.2, 96.4, 54.5, 95.9], [-7.5, 5.3, -6.9, 5.5], [30.1, 122.5, 33.3, 123.0], [92.1, 71.8, 91.7, 72.8, 93.9, 73.3, 94.4, 74.0, 91.0, 77.1], [76.4, 57.0, 72.9, 56.7, 69.3, 54.0, 67.7, 53.5], [59.2, 86.3, 59.4, 86.6], [85.0, 11.5, 87.2, 10.8], [13.0, 4.6, 7.0, 4.6, -1.0, 6.2, -3.1, 5.9], [37.2, 49.1, 41.1, 46.8, 42.5, 46.9, 43.8, 45.4, 48.9, 42.2], [27.5, -4.0, 23.8, -2.8, 17.2, -2.9], [23.2, 15.7, 20.9, 11.4], [-11.9, 1.7, -12.2, 4.2, -9.6, 6.1, -7.1, 6.7, -5.3, 5.5], [3.9, -4.7, 5.0, -6.3, 2.8, -7.1], [-9.8, -10.9, -8.3, -12.9], [9.4, -9.7, 7.1, -8.0], [1.4, -15.3, -5.8, -14.5, -6.5, -13.6, -6.8, -10.2, -7.9, -8.6, -11.1, -7.3, -14.9, -7.1, -14.9, -6.1, -16.4, -5.6, -17.9, -2.9, -16.7, -1.0, -15.0, -0.5], [-1.6, -6.7, -4.3, -4.7], [13.1, -11.3, 11.5, -4.6, 12.0, -1.8, 13.1, -0.4, 16.6, 0.8, 23.4, 0.6, 25.2, 1.7], [-1.6, -6.7, -0.7, -9.1, 7.4, -14.0], [-3.9, -0.9, -1.6, -6.7], [8.2, -1.5, 6.3, -5.4, 5.1, -5.9], [-14.0, -9.3, -11.5, -9.7, -9.5, -11.3, -8.8, -13.1, -9.6, -16.4, -8.7, -17.5, 2.0, -20.0, 7.7, -20.6], [-3.2, 72.5, -3.7, 72.3], [85.5, 3.8, 83.6, 5.8, 82.9, 7.8], [89.2, 3.9, 87.2, 2.6, 86.2, 0.7, 85.2, 1.3, 85.5, 3.8], [94.0, 7.1, 93.0, 11.7], [89.2, 4.6, 87.8, 7.7, 86.6, 8.4, 85.1, 8.3], [89.2, 3.7, 92.7, 5.3, 95.7, 8.9], [96.8, 8.2, 100.6, 7.3, 101.7, 5.4], [97.1, 19.0, 96.5, 18.6], [93.4, 41.5, 95.3, 39.4, 95.4, 36.7], [93.7, 45.8, 93.0, 47.5], [88.7, 45.5, 88.7, 47.8, 91.1, 53.0, 88.8, 56.9, 86.1, 58.4, 82.7, 58.9, 77.9, 58.0], [96.5, 18.6, 94.8, 21.8, 92.7, 22.2, 90.9, 23.6, 90.9, 24.7, 93.1, 27.6, 95.6, 27.3, 97.8, 28.5], [89.2, 3.7, 89.2, 8.4, 85.4, 9.4, 84.2, 8.5, 82.3, 8.3, 81.5, 9.3, 81.5, 10.4, 86.4, 16.8, 96.5, 18.6], [86.7, 10.9, 87.2, 10.8], [85.5, 3.8, 86.2, 6.5, 84.5, 8.8], [86.7, 11.0, 87.4, 14.7], [74.5, 3.6, 77.7, 3.2, 80.9, 1.6, 85.4, 0.9], [73.5, 4.7, 73.5, 3.9, 74.5, 3.6], [85.4, 2.9, 84.6, 3.3, 79.6, 2.6], [-21.8, 121.3, -17.0, 118.3, -13.3, 118.1, -6.8, 116.3, -5.4, 117.4, -5.3, 123.5], [-0.0, 126.9, 0.1, 130.2], [-3.5, 107.6, -7.8, 110.0, -10.3, 109.8, -11.5, 111.2], [90.5, 77.0, 92.4, 75.4], [109.9, 73.3, 112.5, 73.0, 113.9, 70.7, 115.3, 70.2], [102.3, 71.5, 98.9, 72.5], [17.1, 129.7, 20.4, 132.1, 24.9, 133.0, 24.7, 134.3, 25.4, 135.9, 26.8, 135.9, 27.6, 137.9, 31.8, 141.9, 31.7, 142.8], [91.8, 128.8, 88.3, 132.0], [63.6, 88.5, 64.5, 87.2, 64.0, 87.2], [68.7, 93.3, 70.0, 95.8, 72.0, 95.1, 73.0, 95.1, 73.7, 96.1, 75.2, 95.4], [28.1, 88.6, 28.9, 88.1, 28.1, 87.1, 25.0, 87.2, 20.2, 84.7, 17.7, 84.3, 17.2, 83.0], [33.5, 83.7, 32.1, 82.3, 31.0, 82.4], [50.5, 60.3, 49.1, 59.9], [-0.8, 41.6, -1.8, 41.7], [35.4, 120.7, 35.4, 121.0], [36.3, 120.9, 36.1, 120.9], [39.3, 22.2, 38.3, 22.5], [37.8, 21.9, 36.7, 22.5], [36.7, 22.5, 35.5, 20.9], [43.7, 60.7, 41.7, 61.0, 36.8, 64.0, 36.2, 66.9, 32.4, 71.8, 28.0, 72.7, 22.5, 78.8, 20.7, 79.2, 18.6, 80.7, 16.1, 81.1], [74.8, 67.1, 75.4, 67.0, 73.5, 69.8], [98.4, -1.5, 97.7, -1.8], [123.8, 143.3, 123.1, 144.6, 122.5, 144.6, 115.8, 142.5, 112.4, 142.2, 106.6, 138.4, 105.3, 138.2], [104.5, 139.8, 103.6, 141.8, 103.9, 144.0], [59.2, 86.3, 59.2, 85.9], [59.4, 86.6, 60.6, 87.3, 60.8, 88.4, 63.6, 88.5, 63.7, 89.4, 65.1, 89.5, 64.5, 90.6, 62.2, 91.8, 61.1, 93.7, 63.8, 93.9, 63.5, 95.6, 65.3, 95.6, 66.5, 97.2, 68.0, 93.8, 69.9, 92.5, 71.2, 90.6, 71.1, 88.6, 72.1, 88.1, 73.5, 88.7], [58.0, 86.2, 58.6, 87.1, 59.3, 87.0], [64.5, 71.7, 65.9, 75.1, 65.7, 78.9, 67.2, 82.7, 70.6, 84.7, 74.2, 89.5, 78.6, 90.7, 79.9, 94.5, 83.1, 97.5], [58.8, 89.7, 58.2, 90.8, 57.1, 90.3, 54.9, 91.0], [57.1, 89.1, 57.4, 87.6, 55.7, 85.8, 58.3, 85.5, 61.1, 84.2, 59.6, 85.6], [37.6, 119.3, 36.8, 120.0], [37.1, 118.7, 37.1, 118.7], [98.3, 122.2, 95.4, 121.9, 93.2, 124.6, 93.2, 126.3, 91.2, 127.1, 91.0, 127.9], [35.8, 47.0, 36.2, 47.6, 34.4, 47.5], [47.6, 130.9, 48.5, 128.1, 50.8, 125.2, 56.1, 123.0], [65.7, 146.0, 64.0, 143.0, 64.0, 141.1], [61.9, 137.8, 55.6, 135.9, 54.4, 136.7, 53.8, 138.7, 52.9, 138.3], [64.0, 141.1, 69.8, 138.9, 72.2, 136.4, 77.6, 133.0], [61.9, 137.8, 64.0, 136.5, 64.5, 135.1], [92.3, 140.0, 86.4, 140.8, 82.9, 143.1, 79.6, 143.7, 78.2, 146.1], [-13.8, 123.1, -11.1, 126.8, -8.2, 128.4, -5.7, 131.0], [23.7, 97.7, 28.7, 97.2, 30.1, 97.8, 31.0, 96.5], [37.7, 108.8, 36.6, 109.3], [1.0, 109.9, 1.5, 109.7], [-9.1, 112.5, -10.2, 112.3], [-9.7, 112.5, -9.1, 112.7], [36.4, 109.4, 37.9, 109.5, 37.3, 110.3, 38.1, 111.8], [-10.8, 110.6, -10.8, 112.4, -9.7, 112.5], [-9.3, 111.7, -7.2, 111.3, -5.8, 108.9], [-2.2, 112.1, -1.0, 111.4, -0.9, 110.2, -0.0, 110.2], [-11.5, 111.2, -11.3, 112.5, -10.1, 113.1, -5.6, 112.1, -0.9, 112.4, -0.2, 110.9, 1.5, 111.0, 3.4, 109.8, 1.5, 107.0, 1.7, 106.4], [15.6, 94.0, 13.9, 95.7], [83.3, 131.2, 85.3, 130.7], [47.6, 130.9, 55.9, 132.3, 58.1, 134.1, 64.5, 135.1], [24.3, 131.2, 25.5, 130.2, 26.7, 127.4, 29.2, 125.6], [77.6, 133.0, 83.3, 131.2], [52.9, 138.3, 45.4, 135.4], [93.9, 74.1, 93.0, 74.5], [10.6, 61.3, 9.9, 60.5], [19.5, 66.1, 20.6, 64.9, 22.9, 66.0], [100.5, 12.6, 103.2, 13.4, 105.2, 14.8], [-8.8, 62.1, -8.6, 60.8, -10.1, 56.0], [-10.1, 56.0, -11.2, 55.1, -17.0, 54.4, -18.5, 53.3, -19.5, 49.9, -21.9, 49.0, -24.5, 48.5, -31.4, 50.0], [-9.6, 65.9, -14.6, 66.5, -16.6, 68.1, -17.4, 70.6, -18.4, 70.9], [17.2, 83.0, 15.7, 86.3, 10.0, 87.7], [16.8, 128.6, 20.5, 124.6, 23.5, 118.8], [34.0, 87.5, 35.3, 86.1, 33.5, 85.4, 33.4, 83.7, 36.8, 84.2, 35.6, 82.9, 34.5, 79.5, 39.4, 81.3, 40.7, 81.0, 40.2, 79.9, 42.7, 77.1, 41.6, 75.3, 42.4, 74.4, 41.3, 74.0, 40.3, 72.6, 42.6, 72.4, 44.0, 71.2, 44.8, 71.7, 45.9, 70.9, 46.3, 69.9, 44.3, 70.1, 43.0, 68.9, 45.7, 67.2, 43.8, 65.8, 44.0, 64.9, 44.8, 63.8, 47.3, 62.7, 51.0, 59.8, 50.7, 58.0, 51.4, 56.6], [96.6, 97.3, 93.7, 96.7, 93.2, 95.0, 90.3, 94.3, 91.2, 92.6, 89.1, 92.3, 89.8, 91.4, 88.9, 89.6, 91.3, 88.0, 93.5, 87.7], [3.0, 92.2, 2.8, 92.3], [64.5, 71.7, 62.6, 72.0, 59.4, 73.9, 57.3, 76.5, 55.6, 77.5, 50.3, 79.2, 44.9, 82.6, 40.6, 83.7, 38.0, 85.8, 36.5, 85.9, 35.2, 86.9], [66.4, 47.7, 66.0, 48.5], [16.1, 81.1, 10.7, 79.9, 4.7, 75.2], [111.3, 31.1, 106.7, 34.4, 104.6, 34.7], [6.8, 29.7, 4.2, 29.0], [8.5, 30.3, 6.8, 29.7], [-4.2, 27.0, -6.2, 27.0, -7.7, 26.3], [25.1, 39.6, 27.7, 40.4], [-7.7, 26.3, -14.0, 25.4], [27.7, 40.4, 47.1, 42.0], [62.1, 36.0, 67.8, 35.8, 68.2, 34.2, 67.3, 33.3, 70.7, 31.0], [-0.4, 41.0, -0.1, 41.4], [1.5, 36.2, 5.3, 33.3, 10.5, 31.1], [0.6, 36.4, 1.5, 36.2], [9.3, 14.7, 8.6, 13.5], [57.2, 1.0, 56.6, 1.3, 57.3, 3.6], [112.2, -11.1, 110.0, -11.3, 109.0, -12.3, 109.4, -13.8, 108.9, -14.8], [100.9, -9.3, 100.5, -13.7, 103.9, -13.6, 108.9, -14.8], [52.7, -5.1, 51.6, -3.2, 49.7, -2.4], [84.0, -2.2, 83.7, -3.6, 80.4, -4.5, 79.1, -5.8], [100.9, -9.3, 102.9, -8.3], [94.3, -3.6, 96.0, -6.5], [61.1, 0.2, 61.2, 0.4], [80.0, -4.8, 80.2, -3.8], [85.7, -3.6, 85.6, -3.6], [83.2, -3.9, 84.0, -4.3], [97.4, -3.4, 97.2, -3.1], [73.6, -21.3, 78.3, -18.2, 77.6, -16.4, 76.9, -9.6, 77.6, -6.7, 79.8, -3.7], [85.5, -4.1, 85.6, -4.0], [52.8, -5.3, 51.2, -4.4], [67.2, -0.4, 69.4, -1.8], [104.0, -7.7, 104.5, -6.0], [83.7, -3.6, 84.0, -4.3, 85.6, -4.2], [109.0, -12.3, 106.7, -11.4, 105.6, -11.5], [51.2, -4.4, 49.8, -3.4], [-0.6, 3.2, 3.0, 4.2], [18.8, 64.8, 18.3, 60.5, 17.5, 59.6], [83.6, -11.3, 83.7, -11.2], [84.1, -12.5, 84.7, -11.3], [84.0, -3.3, 86.8, -3.2], [79.9, -5.0, 80.5, -5.7], [84.2, -13.6, 81.5, -13.0, 80.4, -11.9, 80.1, -10.1], [16.4, 57.5, 15.9, 59.1, 9.5, 59.1, 9.2, 59.9, 9.9, 60.5], [105.3, 138.2, 107.6, 131.7, 108.9, 130.5, 113.7, 128.6, 116.9, 130.1, 119.2, 130.1, 119.7, 129.6, 119.8, 127.1, 121.0, 126.2, 122.2, 126.5, 123.9, 128.9], [30.4, 119.9, 31.7, 118.8, 29.9, 121.9, 30.1, 122.5], [16.3, 129.1, 16.8, 128.6], [7.1, -8.0, 6.5, -8.7, 5.2, -8.8, -1.2, -8.0], [7.1, -8.0, 4.8, -6.5], [-19.4, 62.9, -19.3, 65.3, -18.7, 65.7, -19.8, 67.5, -19.0, 69.3, -17.8, 69.2, -16.8, 66.1, -14.2, 65.3, -12.3, 66.0, -12.5, 66.7, -14.2, 66.9, -15.3, 67.9, -16.1, 69.6, -15.9, 70.4], [-3.7, 39.9, -3.0, 38.7, -3.8, 38.8, -3.7, 39.9], [91.5, 133.8, 95.6, 135.4], [95.6, 135.4, 99.6, 138.2, 104.5, 139.8], [92.7, 129.9, 91.2, 131.9, 91.5, 133.8], [23.6, -7.9, 23.1, -4.7], [32.2, -3.1, 32.8, -2.4], [43.3, 6.9, 44.7, 9.2, 44.3, 10.0, 45.9, 9.9, 47.6, 8.5], [90.2, 130.5, 91.1, 132.4], [72.8, 136.1, 77.0, 137.6, 78.9, 137.7, 86.4, 134.8, 89.6, 136.0], [97.4, -3.4, 100.9, -9.3], [84.9, 127.3, 86.9, 128.3, 91.0, 127.9], [67.7, 48.4, 67.5, 48.5], [-10.5, 8.7, -2.7, 9.9], [63.6, 36.9, 63.7, 36.0], [63.6, 36.9, 66.8, 35.9], [73.5, 36.7, 67.1, 38.5, 65.1, 40.2], [54.5, 95.9, 53.7, 94.3, 54.9, 91.0], [-1.8, 41.9, -3.7, 44.1, -4.3, 47.0, -6.5, 49.6, -7.1, 51.7, -10.4, 54.4, -10.1, 55.3], [19.3, 97.1, 21.6, 98.2, 29.2, 99.7, 33.4, 99.2], [34.0, 98.0, 33.4, 99.2], [32.0, -15.3, 30.9, -8.4], [30.9, -8.4, 32.2, -3.1], [32.2, -3.1, 31.1, 0.9], [-5.3, 142.8, -7.2, 138.2, -11.4, 135.4, -14.5, 134.7], [1.7, 106.4, 2.1, 105.4, 4.4, 104.5, 6.1, 104.8, 6.2, 102.9, 7.2, 102.2, 7.2, 100.2, 11.8, 98.7], [12.3, 98.7, 12.4, 101.1, 13.2, 102.2, 12.8, 103.9, 13.7, 104.8, 20.2, 104.2, 20.6, 105.2, 19.8, 107.1, 16.4, 110.0, 17.2, 110.5, 17.2, 111.1, 21.6, 111.8, 21.2, 113.3, 22.1, 114.3, 25.5, 113.9, 26.3, 112.6, 28.9, 111.8, 30.0, 110.4, 34.6, 111.6], [-12.4, 135.0, -12.5, 132.7, -14.0, 128.4, -17.9, 126.5, -19.5, 124.9], [85.3, 130.7, 90.9, 129.2, 91.0, 127.9], [105.4, 131.0, 102.1, 131.1, 98.7, 129.0, 90.9, 127.7], [54.9, -5.2, 55.7, -5.0, 56.2, -7.9, 58.0, -10.6, 60.9, -12.9, 60.9, -15.5, 62.7, -16.1, 62.7, -17.6, 64.6, -19.1], [17.2, 146.0, 14.3, 145.2, 8.3, 141.6, 3.7, 141.1, 2.1, 141.7, 1.0, 144.7, -1.1, 144.6, -7.0, 147.1, -8.2, 148.4, -7.4, 149.4, -1.2, 149.5, 0.3, 151.2, 2.2, 151.2, 5.9, 153.1, 8.4, 152.9, 9.4, 153.8, 11.2, 153.9, 11.8, 154.8, 13.0, 154.7, 18.3, 157.5, 23.0, 156.6, 23.5, 154.0], [31.7, 142.8, 22.3, 141.7, 20.7, 142.4, 21.9, 145.4, 20.5, 146.0, 17.7, 145.8, 14.2, 148.5], [-10.3, 4.3, -11.4, 4.0], [-7.6, 5.3, -7.6, 5.8, -6.6, 5.6], [97.7, 102.2, 97.1, 102.5], [77.1, -8.9, 78.2, -13.6, 79.4, -14.1], [-2.2, 85.5, -0.3, 81.8, -0.3, 79.8, -3.7, 72.3], [25.2, 1.7, 26.3, 4.8], [34.5, 79.4, 33.9, 78.4, 34.8, 75.8], [105.2, 80.2, 105.3, 82.7], [93.7, 87.3, 95.6, 88.9, 95.5, 87.5], [93.5, 87.7, 94.2, 86.7, 92.3, 86.1, 87.6, 86.5, 85.8, 86.1, 87.0, 85.0, 86.6, 84.2, 87.4, 83.2, 84.2, 84.1, 81.8, 84.0, 82.0, 82.5, 80.1, 82.0, 80.1, 81.3, 83.9, 78.7], [98.6, 101.8, 98.0, 101.5, 97.3, 99.1], [36.2, 25.2, 38.2, 25.2, 38.6, 24.4, 37.0, 22.8], [-6.8, 57.7, -6.7, 57.6], [-9.4, 58.6, -7.0, 57.8], [-5.4, 58.5, -7.4, 57.1, -7.4, 56.5], [-13.4, 89.6, -11.3, 90.1], [9.2, 88.2, 8.9, 88.3], [5.5, 91.3, 3.0, 92.2], [7.0, 89.4, 6.7, 89.7], [5.7, 91.1, 5.5, 91.3], [7.9, 88.9, 7.6, 89.0], [8.9, 88.3, 7.9, 88.9], [6.3, 90.3, 5.9, 90.7], [6.7, 89.7, 6.6, 89.9], [7.6, 89.0, 7.3, 89.2], [9.9, 87.7, 9.2, 88.2], [6.6, 89.9, 6.3, 90.3], [10.0, 87.7, 9.9, 87.7], [5.8, 90.9, 5.7, 91.1], [7.3, 89.2, 7.0, 89.4], [5.9, 90.7, 5.8, 90.9], [2.8, 92.3, 0.5, 93.0, -6.1, 97.8, -9.2, 102.8, -10.4, 102.9, -13.7, 100.9], [95.8, 106.8, 94.9, 104.9, 92.6, 104.9, 90.9, 104.0, 91.5, 102.2, 90.5, 102.2], [98.6, 101.8, 99.4, 103.5], [28.1, 88.6, 28.5, 88.5], [96.0, 96.6, 94.3, 96.4, 94.4, 95.1], [99.6, 107.8, 96.5, 108.8, 95.6, 109.6, 96.1, 110.1], [91.5, 102.2, 89.8, 100.9, 92.4, 101.3], [99.6, 107.8, 101.4, 108.1], [-7.4, 141.1, -7.7, 141.8, -10.1, 142.8, -13.9, 142.9, -15.2, 142.4, -17.6, 145.4, -19.0, 142.8, -20.9, 141.6, -22.1, 139.7], [6.0, 134.4, 6.1, 134.5], [19.6, 137.5, 21.7, 137.9, 25.0, 140.2, 30.1, 141.6, 31.7, 142.8], [16.4, 136.0, 19.6, 137.5], [22.0, 145.2, 23.6, 148.2, 25.0, 149.3, 25.2, 151.7, 30.1, 153.3, 32.0, 152.7, 31.6, 155.5], [31.7, 142.8, 38.4, 145.8, 42.4, 148.6, 47.5, 149.3, 52.5, 148.7, 56.5, 149.8, 60.3, 151.8, 69.7, 153.8, 72.2, 156.1, 72.0, 157.5, 69.9, 158.9, 66.2, 160.0], [64.7, 47.1, 63.1, 46.2], [34.6, 47.4, 34.7, 47.3], [105.0, 80.1, 108.8, 77.9, 105.6, 77.8, 103.2, 79.4, 100.2, 79.7], [52.4, 92.0, 50.1, 92.6], [105.0, 80.1, 101.3, 81.4, 102.1, 80.6], [87.0, 84.8, 89.3, 84.8, 88.8, 85.2], [23.5, 153.8, 24.0, 153.6, 27.2, 157.1, 27.8, 157.0, 28.2, 155.2, 28.8, 154.8, 30.2, 155.8, 31.6, 155.5, 34.4, 156.6, 35.2, 156.4, 33.6, 150.6, 34.6, 148.1, 30.4, 146.2, 28.1, 148.1, 26.8, 146.3, 24.6, 146.2, 23.3, 144.1, 21.5, 143.0, 23.9, 141.5], [108.3, 94.5, 108.3, 95.5, 113.2, 97.8, 114.1, 98.9], [59.1, 74.4, 59.3, 72.9], [63.0, 53.2, 59.6, 56.9, 57.9, 57.4, 53.9, 56.6, 53.1, 55.9, 43.7, 60.7], [64.7, 49.5, 63.6, 47.5, 63.9, 47.0], [94.9, 12.1, 93.0, 11.7], [56.0, 24.3, 53.5, 22.4, 53.4, 17.0], [61.7, 31.5, 61.3, 30.6, 60.0, 30.7, 59.3, 29.2, 59.6, 27.8, 58.8, 27.5, 58.3, 25.9, 56.6, 26.0], [68.1, 35.5, 72.4, 34.4, 73.3, 33.4], [61.1, 30.1, 64.6, 29.9], [96.5, 18.6, 100.2, 17.4], [59.4, 85.4, 59.2, 85.2], [59.6, 85.6, 59.4, 85.4], [59.2, 85.2, 59.2, 85.0], [68.0, 93.8, 67.2, 93.5, 67.4, 92.7, 69.1, 92.7], [95.6, 88.9, 96.5, 89.6, 97.6, 89.2], [94.4, 95.1, 93.6, 95.3], [66.4, 17.2, 67.4, 18.9, 65.5, 21.2], [63.4, 24.0, 63.0, 27.4], [65.5, 21.2, 63.3, 23.2, 63.4, 23.9], [96.0, -6.5, 97.2, -10.5, 96.4, -15.3], [90.8, -3.9, 90.2, -4.5, 93.8, -8.2, 96.4, -15.3], [85.5, -4.4, 85.5, -4.5], [86.5, -3.8, 86.5, -4.2], [58.0, 86.2, 56.6, 86.4], [60.9, 28.7, 60.7, 29.9, 61.3, 30.6], [48.9, 16.4, 48.1, 15.8], [-6.6, 139.9, -6.2, 138.3, -4.0, 136.9], [51.8, -4.4, 52.2, -4.7], [25.6, 61.7, 25.8, 62.4], [110.8, -2.8, 107.6, -3.2, 105.6, -1.5, 105.3, -0.5], [36.6, 119.9, 36.2, 120.1], [55.2, 30.9, 57.1, 28.0, 56.0, 25.3, 56.2, 23.1, 55.3, 19.8, 56.1, 17.7, 57.7, 15.8, 57.5, 14.5, 64.4, 12.4, 65.8, 10.5, 70.5, 9.7, 71.6, 10.8, 71.8, 14.6, 73.4, 17.6, 69.3, 23.1, 75.6, 22.7], [61.7, 31.5, 61.9, 31.9, 60.5, 32.7, 60.6, 34.0, 61.9, 35.0, 61.7, 36.0, 63.8, 36.3], [63.0, 27.4, 63.6, 29.0], [53.4, 17.0, 54.0, 13.3], [49.8, 7.9, 49.7, 7.2, 51.8, 6.2], [42.3, 10.1, 42.3, 10.2], [42.5, 10.1, 42.3, 10.1], [42.0, 10.3, 42.9, 10.4], [41.6, 10.0, 41.7, 9.9], [111.4, 12.6, 113.6, 12.0], [77.4, 57.5, 76.7, 56.3, 75.7, 55.9], [51.7, 98.1, 53.1, 97.7], [88.1, 133.8, 92.1, 139.1, 94.1, 145.8, 97.9, 149.5], [88.1, 133.8, 90.1, 133.1, 91.4, 133.5], [31.1, 121.4, 34.5, 121.6], [34.5, 121.6, 34.8, 122.0], [33.3, 123.0, 33.1, 123.6, 34.8, 124.6, 38.1, 122.3, 39.8, 122.9], [13.9, 95.7, 13.1, 97.7, 12.2, 98.2], [105.5, -3.4, 107.5, -5.0, 112.1, -2.9], [112.2, -11.1, 114.0, -14.7, 116.2, -16.7], [112.1, -2.9, 112.9, -2.5], [105.4, 6.8, 105.0, 3.8, 106.2, 2.4], [105.3, -0.5, 107.5, 7.7, 110.9, 12.6], [106.6, 3.7, 106.3, 1.3, 106.9, 0.9, 108.4, 2.2, 108.6, 6.5, 111.2, 9.7, 112.2, 9.9], [102.9, -8.3, 105.1, -7.7, 109.7, -8.5, 111.3, -9.1, 112.2, -11.1], [85.6, 92.0, 85.8, 91.6, 84.6, 91.4], [99.3, 102.7, 100.1, 103.1], [56.1, 123.0, 62.0, 119.8], [104.4, 34.8, 104.5, 35.3], [-13.8, 123.1, -7.0, 124.0, -5.3, 123.5], [114.1, 13.7, 113.8, 15.4, 112.8, 16.4, 99.6, 23.5], [109.7, 18.2, 109.0, 18.0], [111.4, 12.6, 105.7, 11.2, 105.9, 7.3, 104.2, 6.5], [90.0, 30.9, 90.0, 30.8], [72.2, 3.5, 72.1, 3.4], [72.1, 3.4, 71.8, 3.1], [-4.2, 27.0, -8.4, 22.2, -10.8, 22.1, -12.8, 20.0], [67.5, 49.8, 67.7, 53.5], [66.0, 48.5, 64.7, 49.5, 63.0, 53.2], [29.7, -18.6, 27.6, -14.9, 29.8, -12.6, 28.0, -11.1], [22.4, -4.9, 22.7, -6.3, 22.1, -6.8], [18.3, -4.8, 20.0, -5.2], [22.6, -4.6, 22.6, -4.6], [19.5, -4.9, 19.5, -4.8], [22.6, -4.6, 22.5, -4.8], [22.5, -4.8, 20.0, -5.2], [22.4, -4.9, 22.1, -4.7], [36.7, 120.8, 36.7, 120.9], [36.6, 120.7, 36.7, 120.8], [36.5, 120.6, 36.6, 120.7], [36.2, 120.1, 36.5, 120.4], [36.5, 120.4, 36.3, 120.9], [36.3, 120.9, 36.0, 121.1], [35.7, 121.4, 35.6, 121.9], [36.0, 118.5, 36.2, 118.6], [36.2, 118.6, 36.5, 119.3], [38.3, 22.5, 39.3, 20.6, 38.7, 19.5, 38.0, 19.8], [36.9, 22.9, 35.6, 24.2, 34.6, 23.5], [33.6, 23.5, 32.6, 23.7], [36.7, 22.5, 36.9, 22.9], [33.6, 23.5, 32.0, 22.7], [9.6, 31.6, 8.2, 35.1], [7.6, 41.5, 6.0, 39.6, 5.8, 37.1, 3.8, 33.3, 4.2, 29.0], [13.2, 31.5, 12.9, 31.1], [-0.0, 63.6, -0.6, 63.8], [2.2, 62.4, -0.0, 63.6], [2.2, 62.4, 3.7, 62.0], [5.5, 63.0, 2.7, 63.1, 2.2, 62.4], [5.5, 63.0, 7.6, 62.5, 11.4, 63.0, 11.0, 61.7, 8.7, 60.0, 8.9, 58.7, 10.2, 58.1, 14.8, 58.6, 16.4, 56.5, 18.9, 59.0, 20.5, 59.7, 21.8, 56.0, 20.8, 53.8, 22.9, 53.0, 23.0, 52.1, 25.9, 51.1, 25.9, 49.9, 25.2, 49.1], [9.9, 60.5, 13.0, 61.3, 13.4, 61.0, 13.0, 60.3, 14.5, 60.0], [13.0, 60.4, 11.5, 60.2], [14.7, 60.5, 12.6, 59.4, 11.4, 59.6], [18.8, 64.8, 19.5, 66.1], [64.3, 42.0, 63.8, 41.0, 64.4, 37.1], [64.4, 37.1, 63.8, 36.3], [42.3, 41.6, 41.5, 40.2, 42.4, 37.9, 42.1, 34.4, 45.4, 30.1], [93.1, 143.1, 94.6, 142.4, 97.7, 143.4, 103.9, 144.0], [104.0, 34.6, 104.3, 34.5], [106.3, 19.7, 105.8, 19.4], [96.3, 15.5, 97.7, 14.9], [105.8, 19.4, 104.6, 16.9, 103.2, 16.1, 103.2, 15.0], [103.2, 15.0, 101.1, 15.1], [92.2, 18.0, 94.6, 16.0, 96.3, 15.5], [103.3, 15.2, 99.8, 15.4], [109.1, 25.6, 110.2, 21.5], [115.9, 14.9, 114.0, 18.1, 110.9, 21.2, 107.9, 22.2, 104.2, 25.3], [104.3, 34.5, 106.2, 34.0], [106.2, 34.0, 112.3, 26.4], [109.6, 27.1, 113.5, 26.2, 115.5, 25.0, 117.5, 21.9, 117.9, 20.2], [105.7, 9.5, 105.0, 9.2], [82.3, 8.3, 82.9, 7.8], [99.2, 49.8, 99.3, 51.1], [99.6, 49.8, 101.9, 50.8, 103.1, 50.1], [102.3, 50.8, 103.7, 51.9, 105.5, 51.3], [119.4, 39.3, 118.4, 40.5, 119.6, 41.9, 118.2, 42.8, 111.8, 40.4], [36.9, 27.2, 36.9, 26.7, 35.2, 25.9, 36.2, 25.2], [35.3, 26.0, 33.6, 25.7], [36.7, 27.4, 34.8, 26.8, 34.3, 27.4], [-4.5, 4.2, -4.0, 3.7, -4.3, 4.1], [41.6, -1.0, 43.3, 6.6, 42.3, 8.0], [41.9, -5.1, 41.6, -1.0], [27.6, -15.3, 22.3, -12.7, 22.0, -10.4, 22.8, -8.7], [23.8, -8.4, 22.8, -8.7], [22.8, -8.7, 18.0, -6.5, 16.9, -5.0], [23.6, -13.2, 23.0, -12.2, 23.3, -11.1, 25.2, -10.2, 25.8, -10.6], [18.8, -5.7, 23.8, -8.4], [32.5, 92.5, 32.0, 93.2], [22.3, 53.1, 23.1, 53.6], [27.0, 48.3, 27.0, 48.1], [34.2, 47.7, 33.9, 47.5], [110.9, 1.7, 112.6, 2.8, 113.7, 4.9, 112.7, 6.9], [112.8, 10.4, 112.3, 9.2, 112.7, 6.9], [99.2, 26.5, 103.0, 26.8, 104.2, 25.3], [89.0, 56.6, 89.9, 57.4], [96.3, 106.6, 95.8, 106.8], [101.4, 108.1, 99.9, 107.5, 99.2, 106.0, 96.3, 106.6], [42.0, 76.2, 41.7, 76.2], [16.4, 115.6, 16.2, 116.2, 19.1, 120.8, 21.9, 122.2], [28.9, 28.6, 29.8, 25.1, 31.7, 23.6], [36.1, 20.5, 37.7, 20.0], [2.8, -7.1, -1.6, -6.7], [-11.6, 1.1, -11.6, 2.4], [-6.3, 3.3, -6.2, 4.0], [105.2, 14.8, 105.4, 15.3], [95.7, 8.9, 100.5, 12.6], [101.7, 5.4, 97.7, 3.1, 93.8, 3.3, 91.6, 1.5, 89.6, 2.2], [104.1, 6.0, 104.2, 5.4], [95.7, 8.9, 96.8, 8.2], [98.2, 10.9, 99.0, 10.4], [101.7, 5.4, 104.2, 6.5], [92.3, 1.7, 93.1, 1.7, 93.3, 0.6], [108.1, 37.3, 109.8, 38.5], [104.4, 34.7, 104.2, 34.7], [104.6, 34.7, 104.4, 34.7], [35.5, 47.0, 35.8, 47.0], [35.8, 47.3, 36.0, 47.2], [35.8, 47.2, 35.8, 47.3], [34.4, 47.2, 33.4, 46.8], [35.3, 25.3, 36.2, 25.2], [-3.7, 142.4, -1.0, 141.4, 2.5, 136.5, 8.1, 132.3, 16.3, 129.1], [118.5, 28.2, 116.4, 28.1, 114.3, 28.9, 111.3, 31.1], [73.7, 96.1, 73.8, 98.0, 72.3, 99.6, 73.5, 100.1, 73.8, 101.3, 75.6, 99.5, 74.4, 100.5], [55.4, 103.7, 56.7, 103.8], [35.4, 121.0, 35.5, 121.1], [35.3, 120.5, 34.0, 120.7, 35.4, 120.7], [35.5, 120.9, 35.3, 120.8], [104.5, 139.8, 105.3, 138.2], [98.1, 143.5, 98.5, 142.7], [13.9, 59.6, 13.9, 59.7], [108.8, 93.8, 105.6, 92.9, 105.3, 91.4, 107.7, 90.2, 105.7, 89.1], [104.2, 6.5, 98.4, -1.5], [47.8, 26.5, 51.1, 31.3, 54.0, 32.6], [97.2, 89.5, 96.4, 88.9, 97.3, 88.2], [103.2, 93.6, 103.5, 94.3, 101.3, 95.8, 102.0, 96.5, 101.3, 97.5, 101.9, 97.9, 100.8, 99.8], [-9.3, 43.2, -9.5, 42.3], [-11.9, 40.1, -11.1, 41.3], [27.0, 47.9, 26.8, 47.7], [27.0, 48.1, 27.0, 47.9], [34.9, 25.3, 35.3, 25.3], [34.2, 25.2, 34.9, 25.3], [85.6, -3.3, 85.6, -3.3], [54.8, -5.4, 54.9, -2.4, 57.3, 1.0, 58.1, 0.2, 61.1, 0.2, 61.0, -1.8, 62.6, -3.9], [-3.1, 5.9, -4.5, 6.2, -7.2, 8.5, -10.5, 8.6], [32.8, 49.9, 35.0, 49.4], [95.4, 48.0, 93.7, 47.2, 94.0, 45.2], [84.9, 127.3, 83.3, 128.6], [20.8, 53.8, 21.5, 53.9], [76.7, 27.1, 77.8, 27.2], [76.7, 27.1, 76.1, 26.5], [32.0, 88.1, 32.7, 87.3], [31.2, 81.7, 32.2, 81.1], [31.6, 81.5, 33.4, 81.8], [38.7, 79.6, 37.2, 80.3], [35.9, 79.2, 36.3, 78.8], [39.2, 80.2, 38.7, 79.6], [48.5, 59.1, 48.6, 59.3], [51.1, 58.8, 48.5, 59.1], [-2.0, 86.3, -1.6, 86.3], [-1.4, 86.4, -2.4, 87.1], [73.5, 69.8, 73.2, 70.1], [100.8, 107.5, 101.1, 107.9], [100.7, 107.8, 100.7, 107.5], [32.7, 83.4, 32.0, 82.6, 30.9, 82.7, 31.2, 81.7], [32.1, 23.0, 32.2, 22.5, 31.5, 22.5], [-9.6, 144.6, -9.5, 144.5], [-12.3, 144.9, -9.6, 144.6], [-12.1, 145.5, -12.3, 145.1], [77.1, 57.4, 76.4, 57.0], [77.8, 57.9, 77.1, 57.4], [107.1, 133.5, 115.6, 132.5, 121.4, 134.8, 123.6, 134.9], [-3.7, 34.9, -3.7, 32.5, -2.9, 31.0], [47.6, 94.7, 50.2, 93.9], [47.5, 94.2, 47.6, 94.7], [36.2, 92.0, 36.2, 91.9], [48.7, 85.8, 48.4, 86.5], [47.7, 85.7, 47.2, 86.2], [47.5, 94.2, 50.3, 93.0], [-3.8, 142.6, -3.7, 142.4], [-9.5, 144.5, -3.8, 142.6], [36.8, 120.0, 36.6, 119.9], [37.4, 119.2, 37.2, 119.4], [29.4, 114.5, 31.3, 113.7], [23.5, 118.8, 29.4, 114.5], [36.6, 120.0, 36.8, 120.1], [36.4, 120.2, 36.4, 120.2], [36.4, 120.2, 36.7, 120.4], [36.8, 120.1, 36.8, 120.1], [13.7, 60.2, 14.1, 60.3], [-14.7, 47.7, -12.6, 49.1, -11.9, 48.6, -11.1, 49.6], [-7.0, 65.0, -6.3, 63.7, -3.4, 63.2], [39.8, 122.9, 41.8, 122.7], [83.6, 128.5, 83.9, 128.7], [83.8, 128.2, 84.0, 128.3], [103.1, 37.5, 102.3, 36.3, 94.6, 33.2, 93.1, 33.7, 88.5, 33.3, 87.6, 35.8, 88.5, 37.5], [-1.8, 41.7, -2.0, 42.1], [28.2, 52.8, 28.6, 53.7, 30.8, 52.6], [17.8, 58.0, 17.2, 58.4, 16.6, 57.5], [30.2, 57.2, 29.6, 56.2], [36.7, 53.6, 37.3, 54.1], [37.6, 54.9, 37.0, 55.5], [52.5, 41.4, 52.3, 43.9], [52.3, 43.9, 52.7, 44.1], [48.6, 100.1, 49.3, 101.0, 48.6, 101.0], [48.9, 98.7, 48.2, 98.8], [49.1, 99.1, 48.7, 99.1], [54.5, 95.9, 55.5, 95.8, 55.9, 94.8, 55.2, 94.7], [57.6, 90.4, 55.7, 89.1, 55.9, 90.7], [58.7, 89.7, 58.1, 89.0, 59.1, 87.7], [59.1, 87.5, 59.2, 87.5], [66.4, 81.2, 65.6, 82.7, 63.7, 83.4], [64.3, 83.4, 63.8, 83.8], [-7.4, 56.5, -5.8, 54.6, -6.8, 53.6], [91.9, 75.3, 91.5, 76.1], [93.0, 74.5, 91.9, 75.3], [54.9, 91.0, 52.4, 90.4], [54.9, 91.0, 54.1, 89.5, 54.4, 88.4, 56.3, 88.5, 58.4, 89.8, 59.8, 88.7], [27.6, 54.4, 27.3, 53.4, 27.9, 52.9, 27.3, 52.1], [28.2, 52.8, 27.8, 51.5], [27.0, 50.5, 28.4, 50.2, 29.3, 51.1], [77.9, 58.0, 78.9, 59.2, 84.5, 61.4], [87.0, 12.8, 88.6, 12.9], [82.7, 11.5, 83.7, 11.1, 85.0, 11.5], [88.2, 0.2, 87.0, 1.1], [-8.8, 62.1, -10.7, 63.3, -11.4, 66.1], [17.7, -4.9, 18.3, -4.8], [17.2, -2.9, 17.2, -4.0, 16.2, -4.8, 16.9, -4.2], [18.0, -6.5, 17.2, -6.9], [31.5, -6.2, 30.6, -4.3, 30.1, -4.3], [30.9, -8.4, 29.5, -7.4, 29.0, -6.0], [30.1, -4.3, 29.3, -4.6, 28.9, -6.0, 26.0, -2.6, 27.5, -1.7], [38.5, 5.1, 33.5, 6.0, 32.8, 5.8, 32.5, 4.5], [32.4, 4.4, 32.4, 4.4], [32.5, 4.5, 32.4, 4.4], [68.3, -1.0, 68.3, -3.0, 69.6, -4.5], [70.3, -5.9, 69.4, -5.6, 69.5, -1.0], [31.4, 23.9, 25.1, 22.9, 23.7, 22.0, 23.7, 21.3], [31.1, 24.2, 30.7, 24.1], [34.7, 23.1, 33.6, 23.5], [2.6, 28.6, 2.5, 29.0], [8.8, -9.5, 9.4, -9.0], [11.3, -9.5, 10.3, -8.2, 10.2, -4.2], [-6.2, 5.8, -6.4, 6.0], [-6.3, 5.5, -6.6, 5.7], [-5.9, 5.5, -3.1, 4.9], [42.8, 11.0, 42.2, 10.8], [96.9, 145.5, 96.4, 145.6], [103.9, 144.0, 104.7, 145.2], [95.7, 147.6, 96.5, 145.1, 93.6, 142.8], [34.6, 111.6, 36.6, 111.1, 38.1, 111.8], [94.7, 62.5, 93.2, 62.0, 93.3, 60.5, 99.0, 56.3, 99.3, 51.1], [98.1, 61.2, 92.3, 63.3, 90.1, 63.1], [81.1, 56.1, 85.3, 56.3, 86.7, 55.1, 87.1, 53.7, 88.8, 52.9, 89.0, 51.6, 87.1, 49.6], [83.3, 51.2, 86.6, 50.6, 88.7, 47.6], [103.9, 25.0, 104.2, 25.3], [109.8, 27.6, 109.7, 28.6, 107.5, 29.5, 106.8, 30.9, 104.1, 31.2], [105.1, 25.4, 105.7, 27.0, 105.3, 29.0, 104.0, 31.4, 102.9, 31.6], [110.7, 28.0, 109.8, 27.6, 109.1, 25.6], [109.1, 25.6, 107.0, 24.7, 105.1, 25.4], [74.6, 55.4, 74.2, 55.5, 75.7, 55.9], [81.3, 54.6, 84.8, 54.8, 87.1, 53.7], [-8.8, 72.8, -12.7, 76.9, -13.3, 79.4, -13.2, 83.1, -11.7, 85.4, -11.2, 87.5, -11.2, 92.2], [-1.9, 69.7, -2.2, 69.1, -1.7, 68.8, 1.7, 68.2], [22.9, 66.0, 25.2, 68.5, 26.8, 69.0, 27.6, 70.5, 27.3, 73.1], [103.5, 144.1, 101.2, 145.2, 101.2, 146.1], [6.1, 134.5, 6.2, 134.5], [6.2, 134.5, 8.6, 136.0], [8.6, 136.0, 14.1, 138.0, 19.6, 137.5], [19.3, 97.1, 15.6, 94.0], [35.1, 117.3, 35.0, 117.3], [61.1, 28.3, 62.0, 29.0], [63.3, 23.2, 62.4, 24.2], [60.9, 29.1, 61.3, 30.0], [49.9, 8.0, 49.1, 7.9], [32.0, 23.7, 25.0, 22.4, 20.2, 17.5], [33.6, 21.0, 34.3, 18.9], [32.6, 23.7, 32.0, 23.7], [0.8, 36.1, 0.6, 36.4], [0.6, 36.4, -1.9, 36.8], [0.7, 36.1, 0.5, 35.3, -1.2, 34.6, -6.9, 34.8, -9.8, 36.7, -10.1, 38.1, -12.2, 40.3, -13.6, 40.0, -16.0, 42.0, -18.0, 41.8, -19.9, 43.9, -22.6, 43.0, -23.2, 40.0, -25.0, 39.0], [1.4, -15.3, 2.1, -15.8, 5.1, -15.7, 6.8, -17.0, 8.9, -17.0, 10.1, -15.8, 10.1, -14.4, 13.1, -11.3], [83.3, 128.6, 80.7, 129.9, 78.0, 132.8], [85.6, -3.6, 85.6, -3.3], [32.8, -2.4, 33.1, 1.0, 32.4, 4.4, 31.2, 5.8, 28.9, 5.1], [8.0, -2.8, 7.1, -8.0], [7.5, -12.9, 7.9, -10.8, 7.0, -8.5], [80.8, 126.6, 82.7, 126.9], [97.1, 102.5, 94.8, 101.6, 93.2, 101.9, 92.6, 100.8, 89.6, 100.0, 89.0, 100.5, 89.3, 101.2, 90.5, 102.2], [80.9, 75.9, 77.4, 76.5, 75.8, 76.1, 76.3, 75.0, 80.0, 73.6, 77.4, 72.9, 77.9, 70.8, 76.5, 71.1, 75.5, 70.1, 73.5, 70.7, 72.8, 70.3, 74.8, 66.7, 76.6, 66.0, 76.3, 64.0, 74.9, 61.4, 76.0, 60.1, 76.0, 58.7, 77.8, 57.9], [67.6, 49.8, 67.6, 49.8], [67.6, 49.8, 68.0, 49.8], [34.5, 23.4, 33.6, 23.5], [34.5, 23.5, 34.5, 23.4], [16.0, 62.3, 17.6, 64.0], [14.5, 60.0, 15.1, 60.1, 15.7, 61.9], [33.9, 88.6, 35.5, 87.7, 37.0, 87.9, 37.3, 89.0, 38.1, 89.0, 39.1, 91.4, 40.1, 91.3, 40.3, 89.7, 41.7, 89.3, 41.1, 87.7, 41.4, 87.1, 42.8, 86.7, 44.1, 87.3, 47.7, 85.7], [47.7, 85.7, 48.7, 85.8, 50.7, 83.9, 52.0, 83.7, 50.3, 87.4, 51.0, 91.1, 50.3, 93.0], [38.7, 79.6, 35.7, 79.2, 34.3, 77.3], [17.2, -2.9, 16.0, -3.5, 15.5, -4.5, 15.9, -7.6, 17.0, -10.4], [34.0, 120.7, 33.4, 120.5, 34.6, 119.6, 33.8, 118.8, 34.1, 116.4], [23.9, 113.9, 24.9, 112.7, 26.0, 113.0], [59.4, 125.0, 60.0, 126.7], [59.6, 127.5, 59.3, 124.9, 58.9, 125.0], [60.8, 125.4, 59.3, 124.6], [59.0, 129.0, 61.0, 129.0], [58.9, 128.2, 58.7, 129.2], [58.3, 128.3, 58.2, 129.0], [61.7, 126.3, 61.7, 126.7, 59.8, 126.9, 58.9, 128.2, 56.7, 127.6], [45.4, 135.4, 46.3, 132.6, 47.6, 130.9], [43.3, 140.2, 42.1, 139.0, 42.1, 137.8, 45.4, 135.4], [23.8, -8.4, 23.1, -7.7], [20.0, -5.2, 22.6, -7.4], [101.2, 146.1, 100.6, 147.4], [16.4, 115.6, 18.9, 113.2, 21.6, 111.8], [37.4, 111.4, 36.2, 112.1, 36.3, 113.4, 37.2, 116.2, 38.7, 117.8, 41.0, 117.3, 45.6, 114.4], [34.3, 116.7, 35.2, 116.3, 38.7, 117.8], [-5.6, 3.9, -5.6, 4.0], [-5.6, 3.7, -5.8, 2.7], [36.6, 121.0, 36.5, 121.1], [20.9, 11.4, 25.8, 4.8], [7.8, -13.7, 11.3, -9.5], [-9.8, 36.7, -9.7, 33.9, -10.5, 31.9, -16.1, 29.0, -15.7, 26.8, -16.2, 25.2], [12.1, 41.8, 10.8, 41.0, 6.7, 41.8, 3.6, 46.4], [3.6, 46.4, 2.3, 48.1, 0.5, 48.9], [6.7, 41.8, 5.9, 41.4], [9.3, 14.7, 11.6, 16.4], [78.2, 22.1, 80.0, 19.8, 80.8, 19.6, 82.0, 20.3, 82.6, 23.3, 80.9, 26.2], [26.5, 4.9, 26.5, 5.0], [26.3, 4.8, 26.5, 4.9], [35.0, 49.4, 37.2, 49.1], [59.6, 85.6, 59.2, 85.9], [59.2, 85.9, 58.0, 86.2], [27.8, 52.7, 28.2, 52.8], [-6.8, 5.1, -6.8, 5.1], [19.5, 15.2, 18.9, 13.0], [75.5, 36.3, 73.9, 36.7], [-6.7, 66.0, -7.7, 65.4], [42.7, 9.6, 43.1, 9.8], [42.3, 8.0, 41.9, 8.5, 42.7, 9.6, 42.0, 9.4], [42.2, -6.5, 41.9, -5.1], [42.2, 10.8, 42.2, 10.7], [42.9, 10.5, 42.9, 10.7], [-16.1, 54.7, -14.3, 56.8, -12.8, 56.4, -12.7, 55.2], [78.9, 137.7, 78.9, 138.3, 76.2, 140.4, 64.0, 142.4], [53.9, 138.5, 62.8, 140.4], [44.7, 127.2, 48.5, 128.1], [44.7, 127.2, 46.1, 125.3], [46.7, 127.5, 44.0, 130.7, 40.1, 132.3], [40.1, 132.3, 35.9, 133.5, 33.3, 133.2], [90.3, 9.0, 90.7, 10.9], [106.9, 0.9, 107.3, -0.1, 108.8, -1.1], [105.2, -4.2, 105.7, -3.8], [110.0, -3.8, 109.8, -4.8, 111.9, -4.0, 114.3, -4.7, 115.0, -5.7, 114.8, -7.2], [34.6, 23.5, 34.6, 23.5], [88.3, 132.0, 87.4, 132.9, 88.1, 133.8], [64.0, 141.1, 62.4, 140.0, 61.9, 137.8], [35.6, 120.3, 35.4, 120.4], [35.8, 120.2, 35.6, 120.3], [30.1, 122.5, 31.1, 121.4], [31.3, 113.7, 25.1, 120.6], [-6.7, 66.0, -7.1, 64.8, -8.6, 63.6, -8.8, 62.1], [83.9, 78.7, 80.2, 77.6, 80.9, 75.9], [5.6, 62.0, 6.4, 58.8, 5.7, 55.7], [37.4, 119.4, 38.0, 119.6], [-5.5, 3.9, -5.6, 3.9], [-8.3, -0.2, -6.2, 1.7, -5.7, 1.8, -5.5, 0.9, -4.9, 1.6], [40.6, 26.6, 40.9, 24.7, 40.4, 22.5, 39.6, 22.0, 40.9, 20.3, 39.1, 15.8], [36.0, 26.3, 39.4, 25.5, 39.4, 24.0, 37.7, 22.7], [47.7, 26.8, 47.9, 26.6], [30.9, 43.0, 28.1, 41.3], [28.1, 41.3, 27.7, 40.4], [105.4, 70.3, 102.3, 71.5], [93.3, 143.0, 93.4, 143.1], [23.1, -7.7, 22.6, -7.4], [51.5, -3.9, 51.2, -3.6], [52.1, -4.4, 52.0, -4.4], [51.9, -4.1, 51.6, -3.9], [51.5, -3.9, 51.1, -3.5], [39.4, 16.2, 40.4, 15.0, 38.4, 13.5], [38.4, 13.5, 37.5, 9.3, 38.6, 8.3], [-11.2, 1.0, -12.0, 1.2, -11.9, 1.7], [-10.1, 56.0, -10.0, 55.1, -6.2, 53.2], [-6.2, 53.2, -4.8, 53.2], [-4.8, 53.2, -3.3, 53.3], [-3.3, 53.3, -2.1, 53.7], [59.1, 87.5, 59.1, 87.7], [82.9, 127.0, 84.1, 126.7, 84.9, 127.3], [29.2, 125.6, 31.0, 125.1, 31.8, 124.1], [35.9, 120.0, 35.8, 120.0], [16.2, 129.2, 16.8, 129.5], [16.8, 129.5, 17.1, 129.7], [9.5, 4.9, 9.0, 6.3], [11.0, 4.8, 11.9, 5.8], [26.6, 132.1, 28.3, 131.5, 33.1, 131.5, 35.9, 129.0], [-2.2, 47.8, -1.4, 47.7], [67.5, 49.8, 67.5, 48.5], [-5.3, 143.0, -5.3, 142.9], [25.1, 120.6, 27.8, 120.3], [-1.4, 141.8, -1.3, 141.9], [37.1, 120.7, 36.7, 120.9], [36.5, 120.6, 36.3, 120.9], [37.1, 118.8, 37.2, 118.9], [37.1, 118.7, 37.1, 118.8], [37.2, 118.7, 37.1, 118.7], [37.6, 119.3, 37.6, 119.0], [36.0, 119.5, 36.3, 119.4], [36.3, 119.3, 36.9, 119.3], [51.5, 8.6, 49.9, 8.0], [97.2, 101.7, 96.7, 98.9], [24.7, 14.9, 23.2, 15.7], [35.0, 121.2, 35.5, 120.9], [35.5, 121.1, 35.5, 120.9], [36.2, 120.0, 36.4, 120.2], [29.7, 120.0, 30.1, 119.8], [30.1, 119.8, 30.1, 119.9], [30.1, 119.9, 30.3, 120.0], [30.3, 120.0, 30.4, 119.9], [27.8, 120.3, 28.9, 120.2], [28.9, 120.2, 29.7, 120.0], [91.0, 127.9, 91.8, 128.8], [0.0, 126.0, -0.0, 126.9], [0.2, 125.9, 0.0, 126.0], [39.6, 53.0, 38.8, 53.0, 38.1, 54.4], [39.6, 53.0, 38.7, 53.6], [38.7, 53.6, 38.1, 54.4], [-5.6, 3.9, -5.6, 3.9], [-5.1, 4.5, -5.0, 4.4], [-5.7, 4.5, -6.5, 4.9], [4.2, 29.0, 5.9, 25.5], [0.5, 48.9, 0.0, 47.4, 1.7, 45.5, 2.1, 43.5, 1.2, 42.4, 1.0, 39.1, 1.5, 37.6, 0.6, 36.4], [-2.9, 31.0, -4.1, 27.0], [108.5, 78.3, 109.3, 77.0, 109.0, 73.3], [30.0, 57.2, 29.9, 56.7], [48.9, 16.4, 49.4, 16.2], [15.9, 62.3, 16.0, 62.3], [15.9, 62.2, 15.9, 62.3], [15.7, 62.0, 15.9, 62.2], [15.7, 61.9, 15.7, 62.0], [17.6, 64.0, 18.8, 64.8], [31.9, 131.6, 34.9, 132.0, 38.1, 133.2, 38.4, 133.8, 37.4, 135.4], [84.1, 97.1, 89.4, 97.0, 93.7, 98.7], [83.1, 97.5, 84.1, 97.1], [85.5, 34.1, 87.9, 31.8, 89.9, 31.3], [64.7, 30.4, 71.6, 27.0, 76.7, 27.1], [67.6, -12.6, 65.8, -8.9, 65.6, -5.2, 64.5, -4.0, 62.6, -3.9], [16.6, 57.5, 16.4, 57.5], [4.7, 75.2, -3.2, 72.5], [30.0, 89.7, 31.3, 89.6, 30.7, 91.5], [27.7, 89.5, 27.9, 89.9, 30.0, 89.7], [34.8, 122.0, 35.5, 122.7, 38.1, 121.2, 41.8, 122.1, 42.4, 123.6, 43.2, 123.8, 45.6, 123.1, 46.1, 122.5, 45.9, 121.2, 48.5, 119.9, 49.1, 118.2, 50.6, 118.4, 51.5, 119.8, 52.7, 120.2, 61.4, 119.4, 62.0, 119.8, 61.1, 120.7, 61.3, 123.6, 59.2, 123.7, 57.7, 126.5, 55.3, 127.0, 60.0, 131.0, 60.9, 130.9, 61.3, 128.9, 64.0, 129.3, 64.9, 128.2, 66.6, 129.0, 68.5, 127.5, 69.9, 127.8, 70.7, 126.1, 71.5, 125.8, 73.8, 126.3, 75.4, 128.0, 80.8, 126.6], [54.4, 104.3, 55.0, 109.1], [56.7, 103.8, 56.8, 102.8], [55.6, 102.6, 55.4, 103.3], [-3.2, 57.3, -2.4, 57.7], [16.5, 47.0, 16.5, 47.0], [38.3, 49.0, 37.6, 48.9], [16.3, 129.1, 16.2, 129.2], [34.9, 129.7, 34.4, 129.7], [53.7, 138.8, 57.7, 141.4], [51.2, 137.8, 49.8, 138.7], [64.5, 135.1, 65.9, 134.6, 72.2, 136.4], [103.2, 107.8, 103.2, 107.8], [34.6, 23.5, 34.5, 23.5], [4.6, 122.0, 2.0, 125.0, 0.2, 125.9], [31.0, 96.5, 32.1, 98.3, 34.0, 98.0], [11.8, 98.7, 12.3, 98.7], [12.2, 98.2, 11.8, 98.7], [41.8, 122.7, 42.0, 122.3], [47.9, 23.7, 47.8, 26.5], [48.9, 42.2, 51.0, 42.2], [48.5, 42.2, 48.9, 42.2], [47.1, 42.0, 48.5, 42.2], [43.1, 12.0, 43.2, 12.1], [43.2, 12.1, 44.5, 13.7], [113.2, 78.6, 108.5, 80.7], [61.3, 29.2, 60.9, 28.7], [68.4, 47.9, 68.9, 46.0], [81.3, 36.7, 81.5, 36.3], [81.0, 37.2, 81.3, 36.7], [104.2, 25.3, 104.7, 27.0, 103.9, 28.7, 102.4, 29.4, 99.1, 28.6], [92.7, 78.2, 94.6, 78.1, 95.6, 78.8, 95.5, 80.0, 97.0, 80.1], [106.9, 69.7, 106.8, 72.6, 109.9, 73.3], [91.0, 77.1, 91.4, 78.1, 92.7, 78.2], [105.2, 80.2, 105.0, 80.1], [79.8, 137.6, 79.0, 138.2], [15.2, 21.1, 15.5, 21.0], [15.5, 21.0, 15.7, 21.0], [8.2, -1.5, 8.4, -0.8], [35.8, 119.6, 35.9, 119.6], [35.2, 119.9, 35.5, 119.8], [35.1, 120.0, 35.1, 120.0], [34.9, 120.0, 35.0, 120.0], [34.7, 120.2, 34.9, 120.0], [34.2, 120.3, 34.3, 120.3], [34.5, 120.3, 34.4, 120.4], [34.5, 120.3, 34.5, 120.3], [-5.7, 4.3, -5.7, 4.6], [-5.3, 4.1, -5.6, 4.2], [-6.8, 4.8, -6.9, 4.8], [-6.6, 4.9, -6.7, 5.0], [-7.8, 4.9, -7.6, 5.3], [-8.5, 5.6, -8.0, 5.1], [-7.4, 140.3, -7.4, 141.1], [-7.4, 140.3, -7.8, 138.6, -9.0, 137.4, -8.4, 137.4], [-3.4, 73.0, -3.2, 72.5], [-10.2, 144.7, -10.1, 144.6], [-5.3, 123.5, -3.5, 124.2, -1.0, 126.5, 0.1, 130.2, -0.3, 135.5, 2.1, 137.3], [-16.3, 12.3, -15.6, 11.3, -13.1, 10.5, -11.5, 10.5, -10.6, 12.0, -10.1, 11.5], [5.9, 25.5, 6.8, 27.1, 8.2, 27.2], [31.7, -14.3, 32.8, -7.6, 32.6, -6.4, 31.5, -6.2], [64.3, 42.0, 65.2, 41.6], [34.8, 122.0, 35.0, 121.2], [31.3, 113.7, 31.1, 113.7], [50.3, 93.0, 51.1, 93.4, 51.3, 94.4, 50.5, 95.7, 49.5, 96.0, 49.2, 99.4, 48.6, 100.1, 49.5, 99.9, 50.3, 99.0], [68.8, -14.3, 73.2, -11.3], [89.5, 7.8, 90.3, 9.0], [35.5, 20.9, 36.1, 20.5], [3.0, 4.2, 3.6, 4.3, 3.5, 5.0], [3.5, 5.0, 3.6, 5.2], [-3.9, 1.9, -2.9, 1.5], [-2.9, 1.5, -4.0, -0.4], [-0.4, 4.5, -0.6, 3.2], [54.0, 13.3, 52.8, 9.2]], "start": [43.6, 10.7], "names": {"Böses Horn": [52.8, 53.1], "Großer Lorenzstein": [35.6, 24.8], "Großes Pohlshorn": [95.8, 24.7], "Winterstein": [34.5, 46.9], "Hochhübel": [82.1, 54.2], "Heulenberg": [67.2, 17.9], "Großer Teichstein": [65.9, 39.1]}};
const unb64 = s => Uint8Array.from(atob(s), ch => ch.charCodeAt(0));
TMAP.v = unb64(TMAP.d); SMAP.v = unb64(SMAP.d); SMAP.tr = unb64(SMAP.trail);
// the target of the running example: h(x) for x in km, 0 outside the line
function hP(x) { if (!(x >= 0 && x <= PL)) return 0; const f = x / PDX, i = Math.min(PROF.length - 2, Math.floor(f)), t = f - i; return PROF[i] * (1 - t) + PROF[i + 1] * t; }
const PNORM = PROF.reduce((s, v, i) => s + v * (i === 0 || i === PROF.length - 1 ? 0.5 : 1), 0) * PDX;
const PMEAN = PROF.reduce((s, v, i) => s + v * i * PDX, 0) * PDX / PNORM;
const PMAX = Math.max(...PROF);

// ===================================================================== shared helpers for the running example
function pcBox(lines, title) {   // pseudocode with highlightable lines; set(i, html) fills in values
	const b = h('div', { class: 'pc pc-wide' }, h('div', { class: 'pc-head' }, title));
	const L = lines.map((s, i) => { const e = h('div', { class: 'pc-ln' }); e.innerHTML = `<span class="pc-no">${i + 1}</span><code>${s}</code><span class="pc-val"></span>`; b.append(e); return e; });
	return { el: b, on(...ks) { L.forEach((e, i) => e.classList.toggle('pc-on', ks.includes(i + 1))); }, val(i, s) { L[i - 1].lastChild.innerHTML = s; }, clear() { L.forEach(e => (e.lastChild.innerHTML = '')); this.on(); } };
}
const KM = v => v.toFixed(2) + ' km';
const fr3 = v => String(+v.toFixed(3));
function mulberry(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const gaussR = r => { let u = 0; while (u === 0) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
const logSlider = (label, lo, hi, value, on) => slider(label, Math.log10(lo), Math.log10(hi), 0.01, Math.log10(value), v => on(10 ** v), v => fmt(10 ** v, 2));
// histogram of states (counts H over nb bins on [lo, hi]) against the normalised target fn/norm
function histPlot(p, H, N, nb, lo, hi, fn, norm, col_ = 'rgba(238,119,51,0.55)') {
	const bw = (hi - lo) / nb, x = p.x;
	if (N) H.forEach((v, b) => { const hh = v / N / bw; x.fillStyle = col_; x.fillRect(p.X(lo + b * bw), p.Y(hh), p.X(lo + bw) - p.X(lo) - 0.6, p.Y(0) - p.Y(hh)); });
	const xs = Array.from({ length: 400 }, (_, i) => lo + i / 399 * (hi - lo)); p.clip(() => p.line(xs, xs.map(v => fn(v) / norm), C.blue, 2));
}
const binIdx = (v, nb, lo, hi) => Math.min(nb - 1, Math.max(0, Math.floor((v - lo) / (hi - lo) * nb)));
const PD = [0, PL], PYMAX = 1.25 * PMAX / PNORM;   // plot ranges for the normalised profile
function profAxes(cv, title, o = {}) {
	clearCv(cv); const p = new Plot(cv, Object.assign({ xr: PD, yr: [0, PYMAX], l: 46, r: 10, t: 24, b: 34, xlabel: 'position x along the line (km)' }, o)); p.axes();
	const lab = (nm, xx) => text(cv.x, nm, p.X(xx), p.t + 8, '#555', 11.5, 600, 'center');
	lab('Königstein', PMARK['Königstein']); text(cv.x, 'Elbe', p.X(1.22), p.Y(0) - 12, '#2a5d9a', 11.5, 600, 'center'); lab('Lilienstein', PMARK['Lilienstein']);
	return p;
}
const keys = (...items) => h('div', { class: 'mc-keys' }, ...items.map(([kind, c, t]) => h('span', { class: 'mc-key' }, h('span', { class: 'mc-key-' + kind, style: kind === 'line' ? `border-color:${c}` : `background:${c}` }), t)));

// ===================================================================== Figure 1: the line on the map and the height profile
function terrain(root, o, invalidation) {
	const m = canvas(290, 290), pc = canvas(350, 290);
	const read = h('div', { class: 'mc-read' }, 'Move the mouse over the profile.');
	root.append(row(m, pc), read);
	const T = TMAP, im = document.createElement('canvas'); im.width = T.w; im.height = T.h;
	const ix = im.getContext('2d'), id = ix.createImageData(T.w, T.h);
	for (let k = 0; k < T.w * T.h; k++) { const v = T.v[k], rgb = v === 255 ? [255, 255, 255] : v < 18 ? [120, 160, 205] : demRGB(v / 254); id.data.set([...rgb, 255], k * 4); }
	ix.putImageData(id, 0, 0);
	const sc = Math.min(290 / T.w, 290 / T.h), ox = (290 - T.w * sc) / 2, oy = (290 - T.h * sc) / 2;
	const MX = c => ox + c * sc, MY = r => oy + r * sc, [a0, b0, a1, b1] = T.line;
	let hover = null;
	function draw() {
		clearCv(m); const x = m.x; x.imageSmoothingEnabled = true; x.drawImage(im, ox, oy, T.w * sc, T.h * sc);
		x.strokeStyle = C.orange; x.lineWidth = 2.5; x.beginPath(); x.moveTo(MX(a0), MY(b0)); x.lineTo(MX(a1), MY(b1)); x.stroke();
		['Königstein', 'Lilienstein'].forEach(nm => haloText(x, nm, MX(T[nm][0]) + 6, MY(T[nm][1]) - 12, C.ink, 12, 700));
		haloText(x, 'Elbe', MX(T.w * 0.62), MY(T.h * 0.78), '#2a5d9a', 12, 700);
		haloText(x, 'N ↑', 262, 16, C.ink, 12, 700);
		x.fillStyle = C.ink; x.fillRect(16, 272, 1000 / 40 * sc, 3); haloText(x, '1 km', 16, 262, C.ink, 11, 600);
		if (hover !== null) { const f = hover / PL; dotAt(x, MX(a0 + f * (a1 - a0)), MY(b0 + f * (b1 - b0)), 6, C.orange); x.strokeStyle = '#fff'; x.lineWidth = 1.5; x.stroke(); }
		clearCv(pc); const p = new Plot(pc, { xr: PD, yr: [0, 330], l: 46, r: 10, t: 24, b: 34, xlabel: 'position x along the line (km)', ylabel: 'f(x)  (m above the Elbe)' }); p.axes();
				const xs = PROF.map((_, i) => i * PDX);
		pc.x.fillStyle = 'rgba(68,119,170,0.18)'; pc.x.beginPath(); pc.x.moveTo(p.X(0), p.Y(0)); xs.forEach((v, i) => pc.x.lineTo(p.X(v), p.Y(PROF[i]))); pc.x.lineTo(p.X(PL), p.Y(0)); pc.x.fill();
		p.line(xs, PROF, C.blue, 2);
		[['Königstein', PMARK['Königstein']], ['Lilienstein', PMARK['Lilienstein']]].forEach(([nm, v]) => text(pc.x, nm, p.X(v), p.t + 6, '#555', 11.5, 600, 'center')); text(pc.x, 'Elbe', p.X(1.22), p.Y(0) - 12, '#2a5d9a', 11.5, 600, 'center');
		if (hover !== null) { pc.x.strokeStyle = C.orange; pc.x.lineWidth = 2; pc.x.beginPath(); pc.x.moveTo(p.X(hover), p.Y(0)); pc.x.lineTo(p.X(hover), p.Y(hP(hover))); pc.x.stroke(); dotAt(pc.x, p.X(hover), p.Y(hP(hover)), 5, C.orange); }
		return p;
	}
	const p = draw();
	pc.c.onmousemove = e => { const r = pc.c.getBoundingClientRect(), X = e.clientX - r.left, v = (X - p.l) / p.W * PL; hover = v >= 0 && v <= PL ? v : null; draw();
		read.innerHTML = hover === null ? 'Move the mouse over the profile.' : `x = <b>${KM(hover)}</b> · f(x) = <b>${hP(hover).toFixed(0)} m</b> above the Elbe (${(hP(hover) + 113.7).toFixed(0)} m above sea level)`; };
	pc.c.onmouseleave = () => { hover = null; draw(); };
}
function demRGB(t) {   // green lowland, sandstone brown, light rock tops
	const S = [[0, [196, 214, 170]], [0.35, [222, 214, 168]], [0.6, [196, 160, 112]], [0.8, [160, 122, 86]], [1, [236, 230, 222]]];
	for (let k = 1; k < S.length; k++) if (t <= S[k][0]) { const [a, ca] = S[k - 1], [b, cb] = S[k], f = (t - a) / (b - a); return ca.map((v, i) => Math.round(v + (cb[i] - v) * f)); }
	return S[S.length - 1][1];
}

// ===================================================================== Figure 3: strategies that do not work (and accept–reject)
const STRATS = {
	uni: 'A · positions drawn uniformly on the line',
	up: 'B · random walk that only moves uphill',
	thr: 'C · uniform positions, kept if h(x) > 150 m',
	all: 'D · random walk that always moves',
};
function naive(root, o, invalidation) {
	const cv = canvas(660, 250), NB = 73, NMAX = 20000; let st = 'uni', x, N, tries, H, tm = timer();
	const read = h('div', { class: 'mc-read' });
	root.append(bar(select('Strategy', Object.entries(STRATS), st, v => { st = v; reset(); })), row(cv),
		keys(['line', C.blue, 'target π'], ['band', 'rgba(238,119,51,0.55)', 'histogram of the samples']));
	const ctl = controls(root, invalidation, { step, reset, done: () => N >= NMAX });
	root.append(read);
	function reset() { ctl?.stop(); x = 0.7; N = 0; tries = 0; H = new Float64Array(NB); tm.reset(); draw(); }
	function rec(v) { H[binIdx(v, NB, 0, PL)]++; N++; }
	function step1() {
		if (st === 'uni') { rec(U() * PL); tries++; }
		else if (st === 'thr') { let v; do { v = U() * PL; tries++; } while (hP(v) <= 150); rec(v); }
		else { const y = x + 0.05 * gauss(); tries++; if (y >= 0 && y <= PL && (st === 'all' || hP(y) > hP(x))) x = y; rec(x); }
	}
	function step() { const want = Math.min(NMAX, Math.floor(30 * Math.exp(tm.ms() / 700))); while (N < want) step1(); draw(); return N < NMAX; }
	function draw() {
		const p = profAxes(cv, ''); histPlot(p, H, N, NB, 0, PL, hP, PNORM);
		let m = 0; H.forEach((v, b) => (m += v * (b + 0.5) * PL / NB)); m = N ? m / N : NaN;
		say(read, `${sep(N)} samples`);
	}
	reset();
}

// ===================================================================== Figure 4: flows between two positions, drawn as arrows
function flow(root, o, invalidation) {
	const pc = canvas(660, 270), SIG = 0.3; let xa = 2.3, ya = 2.85, pick = 0, rule = 'all';
	const read = h('div', { class: 'mc-read' });
	root.append(bar(select('Transition', [['all', 'every proposal accepted: P(y | x) = q(y | x)'], ['mh', 'accepted with probability ρ: P(y | x) = q(y | x) ρ(y | x)']], rule, v => { rule = v; p = draw(); }),
		h('span', { class: 'mc-hint' }, 'click the profile to move x, then y')), row(pc), read);
	const q = (b, a_) => Math.exp(-((b - a_) ** 2) / (2 * SIG * SIG)) / (SIG * Math.sqrt(2 * Math.PI));
	function arrow(x, X0, X1, Y, w, c, up) {   // curved arrow from X0 to X1 with line width w
		const mx = (X0 + X1) / 2, cy = Y + (up ? -1 : 1) * Math.max(30, Math.abs(X1 - X0) * 0.35);
		x.strokeStyle = c; x.lineWidth = w; x.lineCap = 'round'; x.beginPath(); x.moveTo(X0, Y); x.quadraticCurveTo(mx, cy, X1, Y); x.stroke();
		const ang = Math.atan2(Y - cy, X1 - mx), L = 7 + w; x.fillStyle = c; x.beginPath(); x.moveTo(X1, Y);
		x.lineTo(X1 - L * Math.cos(ang - 0.45), Y - L * Math.sin(ang - 0.45)); x.lineTo(X1 - L * Math.cos(ang + 0.45), Y - L * Math.sin(ang + 0.45)); x.fill();
	}
	function draw() {
		const p = profAxes(pc, '', { t: 70 }); const xs = PROF.map((_, i) => i * PDX); p.line(xs, PROF.map(v => v / PNORM), C.blue, 2);
		const Px = hP(xa) / PNORM, Py = hP(ya) / PNORM, qq = q(ya, xa), rxy = rule === 'all' ? 1 : Math.min(1, Py / Px), ryx = rule === 'all' ? 1 : Math.min(1, Px / Py);
		const Fxy = Px * qq * rxy, Fyx = Py * qq * ryx, mx = Math.max(Px, Py) * qq, Y = 40, X0 = p.X(xa), X1 = p.X(ya);
		arrow(pc.x, X0, X1, Y, 1 + 9 * Fxy / mx, C.orange, true); arrow(pc.x, X1, X0, Y + 6, 1 + 9 * Fyx / mx, C.purple, false);
		[[xa, C.orange, 'x', X0], [ya, C.purple, 'y', X1]].forEach(([v, c, nm, X]) => { pc.x.strokeStyle = c; pc.x.lineWidth = 1; pc.x.setLineDash([3, 3]); pc.x.beginPath(); pc.x.moveTo(X, Y + 6); pc.x.lineTo(X, p.Y(hP(v) / PNORM)); pc.x.stroke(); pc.x.setLineDash([]); dotAt(pc.x, X, p.Y(hP(v) / PNORM), 5, c); text(pc.x, nm, X, p.Y(0) - 10, c, 13, 700, 'center'); });
		const eq = Math.abs(Fxy - Fyx) < 1e-9 * mx;
		say(read, `flow x → y: π(x) P(y | x) = ${col(C.orange, fmt(Fxy, 3))} · flow y → x: π(y) P(x | y) = ${col(C.purple, fmt(Fyx, 3))} · ` + (eq ? col(C.green, 'equal') : col(C.red, 'unequal')));
		return p;
	}
	let p = draw();
	pc.c.onclick = e => { const r = pc.c.getBoundingClientRect(), v = Math.max(0.01, Math.min(PL - 0.01, (e.clientX - r.left - p.l) / p.W * PL)); if (hP(v) <= 0) return; if (pick === 0) xa = v; else ya = v; pick = 1 - pick; p = draw(); };
}

// ===================================================================== Figure 4: Metropolis on the profile, with live pseudocode
const PC_MET = ['draw ε ∼ N(0, 1);   y = x + σε', 'ρ = min{1, f(y) / f(x)}', 'draw v ∼ U(0, 1)', 'if v < ρ:   x = y        (accept)', 'else:       keep x       (reject)', 'record x'];
function metro(root, o, invalidation) {
	const top = canvas(660, 230), bot = canvas(660, 130), NB = 73, NMAX = 20000, PC = pcBox(PC_MET, 'Metropolis, one step');
	let sig = 0.3, k = 1, seed = 1, rng, x, last, N, acc, H, tr, tm = timer();
	const read = h('div', { class: 'mc-read' });
	root.append(bar(logSlider('Step size σ (km)', 0.01, 5, sig, v => { sig = v; reset(); }),
		select('k =', [['1', '1'], ['1000', '1000'], ['0.001', '0.001']], '1', v => { k = +v; reset(); }),
		button('One step', () => { ctl.stop(); step1(); draw(); })), row(top), row(bot),
		keys(['line', C.blue, 'target π'], ['band', 'rgba(238,119,51,0.55)', 'histogram of x₁, …, x_k'], ['line', C.purple, 'q(· | x)']));
	const ctl = controls(root, invalidation, { step, reset: () => { seed++; reset(); }, done: () => N >= NMAX });
	root.append(read, PC.el);
	const f = v => k * hP(v);
	function reset() { ctl?.stop(); rng = mulberry(seed); x = 0.7; last = null; N = 0; acc = 0; H = new Float64Array(NB); tr = [[0, x]]; tm.reset(); draw(); }
	function step1() {
		const eps = gaussR(rng), y = x + sig * eps, fx = f(x), fy = f(y), rho = Math.min(1, fy / fx), v = rng(), ok = v < rho;
		last = { x, y, eps, fx, fy, rho, v, ok };
		if (ok) { x = y; acc++; }
		N++; H[binIdx(x, NB, 0, PL)]++; tr.push([N, x]); if (tr.length > 800) tr.shift();
	}
	function step() { const t = tm.ms(), want = Math.min(NMAX, Math.floor(t < 5000 ? t / 250 : 20 * Math.exp((t - 5000) / 1200))); while (N < want) step1(); draw(); return N < NMAX; }
	function draw() {
		const p = profAxes(top, '', { r: 64 }); histPlot(p, H, N, NB, 0, PL, hP, PNORM);
		{ const x_ = top.x, X1 = p.l + p.W; x_.strokeStyle = '#888'; x_.lineWidth = 1; x_.beginPath(); x_.moveTo(X1, p.t); x_.lineTo(X1, p.t + p.H); x_.stroke();
			[0, 100, 200, 300].forEach(m => { const Y = p.Y(m / PNORM); if (Y < p.t) return; x_.beginPath(); x_.moveTo(X1, Y); x_.lineTo(X1 + 4, Y); x_.stroke(); text(x_, fmt(k * m, 3), X1 + 6, Y, '#555', 10.5, 400); });
			x_.save(); x_.translate(X1 + 56, p.t + p.H / 2); x_.rotate(Math.PI / 2); text(x_, 'k · f(x)  (unnormalised)', 0, 0, '#555', 11, 600, 'center'); x_.restore(); }
		const X = last ? last.x : x, xs = Array.from({ length: 300 }, (_, i) => X - 4 * sig + i / 299 * 8 * sig);
		p.clip(() => p.line(xs, xs.map(v => Math.exp(-((v - X) ** 2) / (2 * sig * sig)) * 0.6 * PYMAX), C.purple, 1.6, [5, 4]));
		if (last) [[last.x, C.orange, 'x'], [last.y, C.purple, 'y']].forEach(([v, cc, nm]) => {
			if (v < 0 || v > PL) { text(top.x, nm + ' outside the line: f = 0', v < 0 ? p.l + 4 : p.l + p.W - 150, p.Y(0) - 14, C.red, 12, 700); return; }
			top.x.strokeStyle = cc; top.x.lineWidth = 2.5; top.x.beginPath(); top.x.moveTo(p.X(v), p.Y(0)); top.x.lineTo(p.X(v), p.Y(hP(v) / PNORM)); top.x.stroke();
			dotAt(top.x, p.X(v), p.Y(hP(v) / PNORM), 5, cc); text(top.x, nm, p.X(v), p.Y(0) + 12, cc, 12, 700, 'center');
		});
		clearCv(bot); const q = new Plot(bot, { xr: [Math.max(0, N - 800), Math.max(800, N)], yr: PD, l: 46, r: 64, t: 10, b: 34, xlabel: 'step k', ylabel: 'x_k (km)' });
		q.axes(); q.clip(() => q.line(tr.map(t => t[0]), tr.map(t => t[1]), C.orange, 1.2));
		const L = last; PC.clear();
		if (L) {
			PC.val(1, `ε = ${L.eps.toFixed(2)},  ${col(C.purple, 'y = ' + L.y.toFixed(3))}`); PC.val(2, col(C.green, `${fmt(L.fy, 3)} / ${fmt(L.fx, 3)} ⇒ ρ = ${fr3(L.rho)}`));
			PC.val(3, `v = ${L.v.toFixed(3)}`); PC.val(L.ok ? 4 : 5, L.ok ? col(C.green, 'accepted') : col(C.red, 'rejected')); PC.val(6, `x = ${x.toFixed(3)}`);
			PC.on(1, 2, 3, L.ok ? 4 : 5, 6);
		}
		say(read, `step ${sep(N)} · acceptance rate ${N ? (100 * acc / N).toFixed(0) : '–'} %`);
	}
	reset();
}

// ===================================================================== Figure 5: an old map g as an independent proposal; with and without the Hastings factor
const gM = [[0.75, 0.75, 0.45], [0.25, 2.6, 0.6]];   // g: two broad bumps with the wrong weights
const gPdf = v => gM.reduce((s, [w, m, s_]) => s + w * Math.exp(-((v - m) ** 2) / (2 * s_ * s_)) / (s_ * Math.sqrt(2 * Math.PI)), 0);
const gDraw = () => { const k = U() < gM[0][0] ? 0 : 1; return gM[k][1] + gM[k][2] * gauss(); };
function hastings(root, o, invalidation) {
	const cv = canvas(660, 230), NB = 73, NMAX = 30000; let corr = false, x, N, acc, H, last, tm = timer();
	const PC = pcBox(['draw y ∼ g', '', 'draw v ∼ U(0, 1)', 'if v < ρ:   x = y        (accept)', 'else:       keep x       (reject)', 'record x'], 'independent proposal, one step');
	const setRule = () => PC.el.children[2].querySelector('code').textContent = corr ? 'ρ = min{1, f(y) g(x) / (f(x) g(y))}' : 'ρ = min{1, f(y) / f(x)}';
	const read = h('div', { class: 'mc-read' });
	root.append(bar(select('Acceptance probability', [['0', 'Metropolis rule: min{1, f(y)/f(x)}'], ['1', 'with Hastings factor: min{1, f(y) g(x) / (f(x) g(y))}']], '0', v => { corr = v === '1'; setRule(); reset(); }),
		button('One step', () => { ctl.stop(); step1(); draw(); })), row(cv),
		keys(['line', C.blue, 'target π'], ['line', C.purple, 'old map g'], ['band', 'rgba(238,119,51,0.55)', 'histogram of the chain']));
	const ctl = controls(root, invalidation, { step, reset, done: () => N >= NMAX });
	root.append(read, PC.el); setRule();
	function reset() { ctl?.stop(); x = 0.7; N = 0; acc = 0; last = null; H = new Float64Array(NB); tm.reset(); draw(); }
	function step1() { const y = gDraw(), r = hP(y) / hP(x) * (corr ? gPdf(x) / gPdf(y) : 1), v = U(), ok = v < Math.min(1, r); last = { y, rho: Math.min(1, r), v, ok }; if (ok) { x = y; acc++; } N++; H[binIdx(x, NB, 0, PL)]++; }
	function step() { const t = tm.ms(), want = Math.min(NMAX, Math.floor(t < 4000 ? t / 200 : 20 * Math.exp((t - 4000) / 900))); while (N < want) step1(); draw(); return N < NMAX; }
	function draw() {
		const p = profAxes(cv, ''); histPlot(p, H, N, NB, 0, PL, hP, PNORM);
		const xs = Array.from({ length: 300 }, (_, i) => i / 299 * PL); p.clip(() => p.line(xs, xs.map(gPdf), C.purple, 1.8, [5, 4]));
		PC.clear(); if (last) { PC.val(1, col(C.purple, `y = ${last.y.toFixed(3)}`)); PC.val(2, col(C.green, `ρ = ${fr3(last.rho)}`)); PC.val(3, `v = ${last.v.toFixed(3)}`); PC.val(last.ok ? 4 : 5, last.ok ? col(C.green, 'accepted') : col(C.red, 'rejected')); PC.val(6, `x = ${x.toFixed(3)}`); PC.on(1, 2, 3, last.ok ? 4 : 5, 6); }
		say(read, `${sep(N)} steps · acceptance rate ${N ? (100 * acc / N).toFixed(0) : '–'} %`);
	}
	reset();
}

// ===================================================================== Christmas markets along the Elbe (discrete), and the same on a grid (continuous)
const TOWNS = ['Pirna', 'Stadt Wehlen', 'Kurort Rathen', 'Königstein', 'Bad Schandau'], STALLS = [60, 12, 8, 70, 25];
const SSUM = STALLS.reduce((a, b) => a + b), PIK = STALLS.map(b => b / SSUM), short = ['Pir', 'Weh', 'Rat', 'Kön', 'BSch'];
function markP(rule) {   // 5 × 5 transition matrix: neighbours proposed with ½ each, beyond the end = stay
	const P = Array.from({ length: 5 }, () => new Array(5).fill(0));
	for (let i = 0; i < 5; i++) { for (const j of [i - 1, i + 1]) if (j >= 0 && j < 5) P[i][j] = 0.5 * (rule === 'all' ? 1 : Math.min(1, STALLS[j] / STALLS[i])); P[i][i] = 1 - P[i].reduce((a, b) => a + b, 0); }
	return P;
}
const PC_MK = ['draw u ∼ U(0, 1):  u < ½ → downstream, else upstream', 'proposed market j', 'ρ = min{1, w_j / w_i}', 'draw v ∼ U(0, 1)', 'if v < ρ:  move to j;   else stay at i', 'record tonight’s market'];
function markets(root, o, invalidation) {
	let mode = 'disc', tab = 'step', rule = 'mh', sel = null;
	const box = h('div', {}), tabs = h('div', { class: 'mc-tabs' }), tb = {};
	[['step', 'Step by step'], ['mat', 'Transition matrix P']].forEach(([k, t]) => { tb[k] = button(t, () => { tab = k; show(); }); tabs.append(tb[k]); });
	root.append(bar(select('Target', [['disc', '5 Christmas markets'], ['cont', 'height profile on a grid of 60 cells']], mode, v => { mode = v; sel = null; show(); }),
		select('Rule', [['mh', 'Metropolis'], ['all', 'always move']], rule, v => { rule = v; show(); })), tabs, box);
	const acc = (i, j) => (j < 0 || j > 4 ? 0 : rule === 'all' ? 1 : Math.min(1, STALLS[j] / STALLS[i]));
	// ---------------- discrete: step by step
	const cv = canvas(660, 270), PC = pcBox(PC_MK, 'one evening'), info = h('div', { class: 'mc-read' });
	let s, N, T, sub, cur, tm = timer(), NMAX = 20000;
	const stepPane = h('div', {}, bar(button('Next sub-step', () => { ctl.stop(); substep(); draw(); })), row(cv)), ctlRoot = h('div', {});
	const ctl = controls(ctlRoot, invalidation, { step, reset, done: () => N >= NMAX });
	stepPane.append(ctlRoot, info, PC.el);
	function reset() { ctl?.stop(); s = 0; N = 0; T = new Float64Array(5); sub = -1; cur = null; tm.reset(); draw(); }
	function propose() { const u = U(); cur = { i: s, u, j: u < 0.5 ? s - 1 : s + 1, rho: null, v: null, ok: false }; }
	function decide() { cur.rho = acc(cur.i, cur.j); }
	function draw_v() { cur.v = U(); cur.ok = cur.v < cur.rho; }
	function record() { if (cur.ok) s = cur.j; T[s]++; N++; }
	function substep() { sub = (sub + 1) % 4; [propose, decide, draw_v, record][sub](); }
	function evening() { propose(); decide(); draw_v(); record(); sub = 3; }
	function step() { const t = tm.ms(), want = Math.min(NMAX, Math.floor(t < 6000 ? t / 300 : 20 * Math.exp((t - 6000) / 1200))); while (N < want) evening(); draw(); return N < NMAX; }
	function draw() {
		clearCv(cv); const x = cv.x, X = i => 70 + i * 130, Yr = 104, Y0 = 250, Hb = 80, mx = Math.max(...STALLS);
		x.strokeStyle = '#8fb3d9'; x.lineWidth = 9; x.lineCap = 'round'; x.beginPath(); x.moveTo(30, Yr); x.lineTo(630, Yr); x.stroke();
		text(x, '← downstream', 34, Yr + 40, '#2a5d9a', 11, 600); text(x, 'upstream →', 626, Yr + 40, '#2a5d9a', 11, 600, 'right');
		STALLS.forEach((w, i) => { const hh = w / mx * 60; x.fillStyle = 'rgba(68,119,170,0.75)'; x.fillRect(X(i) - 13, Yr - 12 - hh, 26, hh); text(x, 'w = ' + w, X(i), Yr - 20 - hh, C.blue, 11.5, 700, 'center'); text(x, TOWNS[i], X(i), Yr + 20, C.ink, 12, 600, 'center'); dotAt(x, X(i), Yr, 5, '#fff'); });
		if (cur && cur.j >= 0 && cur.j < 5) { x.strokeStyle = C.purple; x.lineWidth = 2; x.setLineDash([5, 3]); x.beginPath(); x.moveTo(X(cur.i), Yr + 52); x.quadraticCurveTo((X(cur.i) + X(cur.j)) / 2, Yr + 70, X(cur.j), Yr + 52); x.stroke(); x.setLineDash([]); dotAt(x, X(cur.j), Yr + 52, 4, C.purple); }
		dotAt(x, X(s), Yr, 9, C.orange); x.strokeStyle = '#fff'; x.lineWidth = 2; x.stroke();
		for (let i = 0; i < 5; i++) {
			const f = N ? T[i] / N : 0; x.fillStyle = 'rgba(238,119,51,0.6)'; x.fillRect(X(i) - 22, Y0 - f / 0.5 * Hb, 44, f / 0.5 * Hb);
			x.strokeStyle = C.blue; x.lineWidth = 3; x.beginPath(); x.moveTo(X(i) - 28, Y0 - PIK[i] / 0.5 * Hb); x.lineTo(X(i) + 28, Y0 - PIK[i] / 0.5 * Hb); x.stroke();
			text(x, N ? f.toFixed(3) : '', X(i), Y0 + 11, C.orange, 11.5, 700, 'center');
		}
		x.strokeStyle = '#999'; x.lineWidth = 1; x.beginPath(); x.moveTo(20, Y0); x.lineTo(640, Y0); x.stroke();
		PC.clear();
		if (cur && sub >= 0) {
			const out = cur.j < 0 || cur.j > 4;
			PC.val(1, `u = ${cur.u.toFixed(2)} → ${cur.u < 0.5 ? 'downstream' : 'upstream'}`); PC.val(2, col(C.purple, out ? 'no market beyond the end' : TOWNS[cur.j]));
			if (sub >= 1) PC.val(3, col(C.green, out ? 'ρ = 0' : rule === 'all' ? 'ρ = 1' : `min{1, ${STALLS[cur.j]} / ${STALLS[cur.i]}} = ${fr3(cur.rho)}`));
			if (sub >= 2) { PC.val(4, `v = ${cur.v.toFixed(2)}`); PC.val(5, cur.ok ? col(C.green, 'v < ρ: move to ' + TOWNS[cur.j]) : col(C.red, 'v ≥ ρ: stay in ' + TOWNS[cur.i])); }
			if (sub >= 3) PC.val(6, `${TOWNS[s]}  (evening ${sep(N)})`);
			PC.on(...[[1, 2], [3], [4, 5], [6]][sub]);
		}
		say(info, `${sep(N)} evenings · orange: fraction of evenings at each market · blue: π_i = w_i / Σw`);
	}
	// ---------------- discrete: the transition matrix
	const matPane = h('div', {}), expl = h('div', { class: 'mc-read' });
	function tableP(M) {
		const t = h('table', { class: 'kt' }); t.innerHTML = '<tr><th>i \\ j</th>' + short.map(c => `<th>${c}</th>`).join('') + '<th>row sum</th></tr>';
		M.forEach((r, i) => { const tr = h('tr', {}); tr.innerHTML = `<th>${short[i]}</th>`; r.forEach((v, j) => { const td = h('td', { style: (i === j ? 'background:#fbf1ee;' : '') + 'cursor:pointer;' + (sel && sel[0] === i && sel[1] === j ? 'outline:2px solid #EE7733;' : '') }, v.toFixed(3)); td.onclick = () => { sel = [i, j]; show(); }; tr.append(td); }); tr.append(h('td', {}, r.reduce((a, b_) => a + b_, 0).toFixed(3))); t.append(tr); });
		const tr = h('tr', {}); tr.innerHTML = '<th>π</th>' + PIK.map(v => `<td style="color:#4477AA;font-weight:700">${v.toFixed(3)}</td>`).join('') + '<td></td>'; t.append(tr);
		return t;
	}
	function explain(P) {
		if (!sel) return 'Click an entry of P to see how it is obtained.';
		const [i, j] = sel, a = TOWNS[i], b_ = TOWNS[j];
		if (i === j) return `P(${a} → ${a}) = 1 − (sum of the other entries in the row) = ${P[i][i].toFixed(3)}: the probability of staying, made of all rejected proposals` + (i === 0 || i === 4 ? ' (including the proposal beyond the end, ½)' : '') + '.';
		if (Math.abs(i - j) !== 1) return `P(${a} → ${b_}) = 0: ${b_} is never proposed from ${a}, because only neighbours are proposed.`;
		return `P(${a} → ${b_}) = q(j | i) · ρ(j | i) = ½ · ${rule === 'all' ? '1' : `min{1, ${STALLS[j]} / ${STALLS[i]}}`} = ${P[i][j].toFixed(3)}. Detailed balance: π_i P_ij = ${(PIK[i] * P[i][j]).toFixed(4)}, π_j P_ji = ${(PIK[j] * P[j][i]).toFixed(4)}` + (Math.abs(PIK[i] * P[i][j] - PIK[j] * P[j][i]) < 1e-12 ? ' (equal).' : ' (unequal).');
	}
	// ---------------- continuous: the profile on 60 cells, normal random-walk proposal
	const ccv = canvas(330, 330), crv = canvas(320, 330), cexp = h('div', { class: 'mc-read' }), cctlRoot = h('div', {}); let cs = 3, csel = null;
	const contPane = h('div', {}, bar(slider('step size σ (cells)', 1, 15, 1, cs, v => { cs = v; csel = null; cres(); })), row(ccv, crv), cctlRoot, cexp);
	let K, cx, cN, cH, ctm = timer(); const CMAX = 30000, CN = 60;
	const cctl = controls(cctlRoot, invalidation, { step: cstep, reset: cres, done: () => cN >= CMAX });
	function kernel() {
		const w = Array.from({ length: CN }, (_, i) => Math.max(hP((i + 0.5) / CN * PL), 1e-9)), P = Array.from({ length: CN }, () => new Float64Array(CN)), Q = Array.from({ length: CN }, () => new Float64Array(CN));
		const qk = d => Math.exp(-d * d / (2 * cs * cs)); let Zq = 0; for (let d = -300; d <= 300; d++) Zq += qk(d);
		for (let i = 0; i < CN; i++) { let s_ = 0; for (let j = 0; j < CN; j++) if (j !== i) { Q[i][j] = qk(j - i) / Zq; P[i][j] = Q[i][j] * (rule === 'all' ? 1 : Math.min(1, w[j] / w[i])); s_ += P[i][j]; } P[i][i] = 1 - s_; }
		const Z = w.reduce((a, b_) => a + b_); return { P, Q, w, pi: w.map(v => v / Z) };
	}
	function cres() { cctl?.stop(); K = kernel(); cx = 10; cN = 0; cH = new Float64Array(CN); ctm.reset(); drawCont(); }
	function cstep1() { let u = U(), j = 0; const r = K.P[cx]; while (j < CN - 1 && u > r[j]) { u -= r[j]; j++; } cx = j; cN++; cH[cx]++; }
	function cstep() { const t = ctm.ms(), want = Math.min(CMAX, Math.floor(t < 4000 ? t / 100 : 40 * Math.exp((t - 4000) / 900))); while (cN < want) cstep1(); drawCont(); return cN < CMAX; }
	function drawCont() {
		const { P, Q, w, pi } = K; clearCv(ccv); const x = ccv.x, S = 300, O = 22, c = S / CN; let mx = 0;
		for (let i = 0; i < CN; i++) for (let j = 0; j < CN; j++) if (i !== j) mx = Math.max(mx, P[i][j]);
		for (let i = 0; i < CN; i++) for (let j = 0; j < CN; j++) { x.fillStyle = i === j ? `rgba(204,51,17,${0.2 + 0.8 * P[i][i]})` : `rgba(68,119,170,${Math.pow(P[i][j] / mx, 0.5)})`; x.fillRect(O + j * c, O + i * c, c + 0.2, c + 0.2); }
		x.strokeStyle = '#999'; x.lineWidth = 1; x.strokeRect(O, O, S, S); text(x, 'to cell j →', O + S / 2, 12, '#555', 11, 600, 'center'); x.save(); x.translate(10, O + S / 2); x.rotate(-Math.PI / 2); text(x, 'from cell i →', 0, 0, '#555', 11, 600, 'center'); x.restore();
		x.strokeStyle = C.orange; x.lineWidth = 1.5; x.strokeRect(O, O + cx * c, S, c);
		if (csel) { const [i, j] = csel; x.strokeStyle = C.ink; x.lineWidth = 2; x.strokeRect(O + j * c - 1, O + i * c - 1, c + 2, c + 2); x.strokeStyle = C.green; x.strokeRect(O + i * c - 1, O + j * c - 1, c + 2, c + 2); }
		clearCv(crv); const ym = Math.max(1.4 * Math.max(...pi), cN ? 1.05 * Math.max(...cH) / cN : 0), p = new Plot(crv, { xr: [0, CN], yr: [0, ym], l: 40, r: 8, t: 14, b: 34, xlabel: 'cell' }); p.axes();
		if (cN) cH.forEach((v, j) => { const f = Math.min(v / cN, p.yr[1]); crv.x.fillStyle = 'rgba(238,119,51,0.6)'; crv.x.fillRect(p.X(j), p.Y(f), p.X(1) - p.X(0) - 0.5, p.Y(0) - p.Y(f)); });
		p.line(pi.map((_, j) => j + 0.5), pi, C.blue, 2); dotAt(crv.x, p.X(cx + 0.5), p.Y(0), 4.5, C.orange);
		let msg = `${sep(cN)} steps · left: P(i → j), staying probability on the diagonal (red), current row (orange) · right: fraction of steps in each cell (orange) against π (blue). Click an entry of P.`;
		if (csel) { const [i, j] = csel;
			msg = i === j ? `P(${i + 1} → ${i + 1}) = 1 − (sum of the other entries in the row) = ${P[i][i].toFixed(3)}: probability of staying in cell ${i + 1}.`
				: `P(${i + 1} → ${j + 1}) = q(j | i) · ρ(j | i) = ${Q[i][j].toFixed(4)} · ${rule === 'all' ? '1' : `min{1, ${w[j].toFixed(0)} / ${w[i].toFixed(0)}}`} = ${P[i][j].toFixed(4)}. Detailed balance: π_i P_ij = ${(pi[i] * P[i][j]).toExponential(3)}, π_j P_ji = ${(pi[j] * P[j][i]).toExponential(3)} (mirror entry, green)` + (Math.abs(pi[i] * P[i][j] - pi[j] * P[j][i]) < 1e-12 ? ': equal.' : ': unequal.'); }
		say(cexp, msg);
	}
	ccv.c.onclick = e => { const r = ccv.c.getBoundingClientRect(), j = Math.floor((e.clientX - r.left - 22) / 5), i = Math.floor((e.clientY - r.top - 22) / 5); if (i >= 0 && j >= 0 && i < CN && j < CN) { csel = [i, j]; drawCont(); } };
	function show() {
		Object.entries(tb).forEach(([k, b_]) => b_.classList.toggle('on', k === tab)); tabs.style.display = mode === 'disc' ? '' : 'none';
		box.innerHTML = ''; o.setCase?.(mode);
		if (mode === 'cont') { box.append(contPane); cres(); return; }
		if (tab === 'step') { box.append(stepPane); reset(); }
		if (tab === 'mat') { const P = markP(rule), piP = PIK.map((_, j) => PIK.reduce((s_, p_, i) => s_ + p_ * P[i][j], 0)), ok = piP.every((v, j) => Math.abs(v - PIK[j]) < 1e-12); expl.innerHTML = explain(P); matPane.innerHTML = ''; matPane.append(tableP(P), expl, h('div', { class: 'mc-read' }, `πP = (${piP.map(v => v.toFixed(3)).join(', ')}) ⇒ `, h('b', { style: `color:${ok ? C.green : C.red}` }, ok ? 'πP = π' : 'πP ≠ π'))); box.append(matPane); }
	}
	show();
}

// ===================================================================== Figure 9: Metropolis–Hastings laboratory in one dimension
const TG1 = {
	prof: { name: 'height profile Königstein–Lilienstein (running example)', f: hP, d: [-0.3, PL + 0.3], x0: 0.7, s0: 0.3 },
	norm: { name: 'standard normal', f: v => Math.exp(-v * v / 2), d: [-5, 5], x0: 0, s0: 2.4 },
	bim: { name: 'two separated peaks', f: v => Math.exp(-((v + 3) ** 2) / 0.5) + Math.exp(-((v - 3) ** 2) / 0.5), d: [-6, 6], x0: -3, s0: 1 },
	cau: { name: 'heavy tails (Cauchy)', f: v => 1 / (1 + v * v), d: [-15, 15], x0: 0, s0: 3 },
	uni: { name: 'uniform on [0, 1] (sharp edges)', f: v => (v >= 0 && v <= 1 ? 1 : 0), d: [-0.5, 1.5], x0: 0.5, s0: 0.5 },
	exp: { name: 'exponential (support x ≥ 0)', f: v => (v >= 0 ? Math.exp(-v) : 0), d: [-0.5, 7], x0: 1, s0: 2 },
	spk: { name: 'narrow spike on a wide base', f: v => Math.exp(-v * v / (2 * 0.05 * 0.05)) + 0.15 * Math.exp(-v * v / 8), d: [-7, 7], x0: 0, s0: 1 },
};
for (const t of Object.values(TG1)) {   // normalisation, mean and plot height on a fine grid
	const n = 20000, a = t.d[0] - 40 * (t === TG1.cau), b = t.d[1] + 40 * (t === TG1.cau), dx = (b - a) / n; let s = 0, m = 0, mx = 0;
	for (let i = 0; i < n; i++) { const v = a + (i + 0.5) * dx, f = t.f(v); s += f * dx; m += v * f * dx; }
	for (let i = 0; i < 2000; i++) mx = Math.max(mx, t.f(t.d[0] + i / 1999 * (t.d[1] - t.d[0])));
	Object.assign(t, { Z: s, mean: t === TG1.cau ? NaN : m / s, ymax: 1.25 * mx / s });
}
const PROPS = { rwn: 'random walk: y = x + σε, ε ∼ N(0, 1)', rwu: 'random walk: y = x + σ√3 (2u − 1), u ∼ U(0, 1)', ind: 'independent: y ∼ N(m, σ²), m = centre of the plot', drift: 'random walk with drift: y = x + σ + σε' };
function lab1d(root, o, invalidation) {
	const top = canvas(660, 230), bot = canvas(660, 140), NB = 70, NMAX = 40000;
	let tg = 'prof', pr = 'rwn', sig = TG1.prof.s0, hast = true, x, N, acc, H, tr, lagS, prev, tm = timer();
	const read = h('div', { class: 'mc-read' });
	const sl = h('span', {});
	const mkSl = () => { sl.innerHTML = ''; sl.append(logSlider(pr === 'ind' ? 'Width σ of g' : 'Step size σ', 0.01, 50, sig, v => { sig = v; reset(); })); };
	const hb = h('label', {}, h('input', { type: 'checkbox', checked: '', onchange: e => { hast = e.target.checked; reset(); } }), ' Hastings factor q(x | y)/q(y | x)');
	root.append(bar(select('Target', Object.entries(TG1).map(([k, t]) => [k, t.name]), tg, v => { tg = v; sig = TG1[v].s0; mkSl(); reset(); }),
		select('Proposal', Object.entries(PROPS), pr, v => { pr = v; mkSl(); reset(); })), bar(sl, hb), row(top), row(bot), keys(['line', C.blue, 'target'], ['band', 'rgba(238,119,51,0.55)', 'histogram of the chain'], ['line', C.purple, 'proposal density at the current state']));
	const ctl = controls(root, invalidation, { step, reset, done: () => N >= NMAX });
	root.append(read); mkSl();
	const T = () => TG1[tg], mid = () => (T().d[0] + T().d[1]) / 2;
	function propose(v) {
		if (pr === 'rwn') return [v + sig * gauss(), 1];
		if (pr === 'rwu') return [v + sig * Math.sqrt(3) * (2 * U() - 1), 1];
		if (pr === 'ind') { const y = mid() + sig * gauss(), g = z => Math.exp(-((z - mid()) ** 2) / (2 * sig * sig)); return [y, g(v) / g(y)]; }
		const y = v + sig + sig * gauss(), q = (b, a) => Math.exp(-((b - a - sig) ** 2) / (2 * sig * sig)); return [y, q(v, y) / q(y, v)];
	}
	function reset() { ctl?.stop(); x = T().x0; N = 0; acc = 0; H = new Float64Array(NB); tr = [[0, x]]; lagS = [0, 0, 0, 0, 0]; prev = x; tm.reset(); draw(); }
	function step1() {
		const [y, hr] = propose(x), r = T().f(y) / T().f(x) * (hast ? hr : 1);
		if (U() < Math.min(1, r)) { x = y; acc++; }
		N++; H[binIdx(x, NB, ...T().d)]++; tr.push([N, x]); if (tr.length > 800) tr.shift();
		lagS[0] += x; lagS[1] += x * x; lagS[2] += x * prev; lagS[3] += prev; lagS[4] += prev * prev; prev = x;
	}
	function step() { const want = Math.min(NMAX, Math.floor(30 * Math.exp(tm.ms() / 800))); while (N < want) step1(); draw(); return N < NMAX; }
	function draw() {
		const t = T(); clearCv(top);
		const p = new Plot(top, { xr: t.d, yr: [0, t.ymax], l: 46, r: 10, t: 24, b: 34, xlabel: 'x' }); p.axes();
				histPlot(p, H, N, NB, t.d[0], t.d[1], t.f, t.Z);
		const xs = Array.from({ length: 300 }, (_, i) => t.d[0] + i / 299 * (t.d[1] - t.d[0])), c0 = pr === 'ind' ? mid() : x + (pr === 'drift' ? sig : 0);
		const qd = xs.map(v => (pr === 'rwu' ? (Math.abs(v - c0) <= sig * Math.sqrt(3) ? 1 : 0) : Math.exp(-((v - c0) ** 2) / (2 * sig * sig))) * 0.5 * t.ymax);
		p.clip(() => p.line(xs, qd, C.purple, 1.5, [5, 4])); if (x >= t.d[0] && x <= t.d[1]) dotAt(top.x, p.X(x), p.Y(0), 5, C.orange);
		clearCv(bot); const q = new Plot(bot, { xr: [Math.max(0, N - 800), Math.max(800, N)], yr: t.d, l: 46, r: 10, t: 20, b: 30, xlabel: 'step k' });
		q.axes(); q.clip(() => q.line(tr.map(z => z[0]), tr.map(z => z[1]), C.orange, 1.1));
		const n = N, mx = lagS[0] / n, my = lagS[3] / n, cov = lagS[2] / n - mx * my, r1 = cov / Math.sqrt((lagS[1] / n - mx * mx) * (lagS[4] / n - my * my));
		hb.style.opacity = pr === 'ind' || pr === 'drift' ? 1 : 0.4;
		say(read, `${sep(N)} steps · acceptance rate ${N ? (100 * acc / N).toFixed(0) : '–'} % · mean ${N ? mx.toFixed(3) : '–'} (exact ${isFinite(t.mean) ? t.mean.toFixed(3) : 'undefined'}) · lag-1 correlation ${N > 10 && isFinite(r1) ? r1.toFixed(2) : '–'}`);
	}
	reset();
}

// ===================================================================== Figure 10: two dimensions; random-walk MH and the Gibbs sampler
const TG2 = {
	cor: { name: 'correlated normal (correlation 0.95)', f: (x, y) => Math.exp(-(x * x - 1.9 * x * y + y * y) / (2 * (1 - 0.9025))) },
	ban: { name: 'banana', f: (x, y) => Math.exp(-x * x / 2 - ((y + 1.6 - 0.7 * x * x) ** 2) / (2 * 0.16)) },
	two: { name: 'two peaks', f: (x, y) => Math.exp(-((x + 1.5) ** 2 + (y + 1.5) ** 2) / 0.5) + Math.exp(-((x - 1.5) ** 2 + (y - 1.5) ** 2) / 0.5) },
	ring: { name: 'ring', f: (x, y) => Math.exp(-((Math.hypot(x, y) - 2) ** 2) / (2 * 0.04)) },
};
function lab2d(root, o, invalidation) {
	const cv = canvas(330, 330), mg = canvas(320, 330), n = 120, L = 3.2, NMAX = 30000;
	let tg = 'cor', alg = 'rw', sig = 0.5, g, R, Q, s, N, acc, rec, path, HX, HY, tm = timer();
	const read = h('div', { class: 'mc-read' }), slw = h('span', {});
	root.append(bar(select('Target', Object.entries(TG2).map(([k, t]) => [k, t.name]), tg, v => { tg = v; build(); reset(); }),
		select('Algorithm', [['rw', 'random-walk Metropolis (normal steps, σ)'], ['gibbs', 'Gibbs sampler (one coordinate from its conditional)']], alg, v => { alg = v; slw.style.opacity = v === 'rw' ? 1 : 0.35; reset(); }),
		slw), row(cv, mg), keys(['dot', C.green, 'accepted proposal'], ['dot', C.red, 'rejected proposal'], ['line', C.orange, 'path of the chain']));
	slw.append(logSlider('σ', 0.02, 10, sig, v => { sig = v; reset(); }));
	const ctl = controls(root, invalidation, { step, reset, done: () => N >= NMAX });
	root.append(read);
	const P = v => (v + L) / (2 * L) * n, V = i => -L + (i + 0.5) / n * 2 * L;
	let img = null;
	function build() {
		const f = TG2[tg].f; g = new Float64Array(n * n); let mx = 0;
		for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const v = f(V(i), V(j)); g[j * n + i] = v; mx = Math.max(mx, v); }
		R = new Float64Array(n * (n + 1)); Q = new Float64Array(n * (n + 1));
		for (let j = 0; j < n; j++) { let t = 0; for (let i = 0; i < n; i++) { R[j * (n + 1) + i] = t; t += g[j * n + i]; } R[j * (n + 1) + n] = t; }
		for (let i = 0; i < n; i++) { let t = 0; for (let j = 0; j < n; j++) { Q[i * (n + 1) + j] = t; t += g[j * n + i]; } Q[i * (n + 1) + n] = t; }
		img = document.createElement('canvas'); img.width = n; img.height = n; const ix = img.getContext('2d'), id = ix.createImageData(n, n);
		for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const t = Math.pow(g[j * n + i] / mx, 0.6), p = ((n - 1 - j) * n + i) * 4; id.data.set([Math.round(244 - 200 * t), Math.round(248 - 160 * t), Math.round(252 - 110 * t), 255], p); }
		ix.putImageData(id, 0, 0);
	}
	const cond = (P_, off, u) => { const tot = P_[off + n]; if (!(tot > 0)) return -1; u *= tot; let lo = 0, hi = n - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (P_[off + m] <= u) lo = m; else hi = m - 1; } return lo; };
	function reset() { ctl?.stop(); s = tg === 'two' ? [-1.5, -1.5] : tg === 'ring' ? [2, 0] : tg === 'ban' ? [0, -1.6] : [-2, -2]; N = 0; acc = 0; rec = []; path = [[...s]]; HX = new Float64Array(40); HY = new Float64Array(40); tm.reset(); draw(); }
	function step1() {
		const f = TG2[tg].f;
		if (alg === 'rw') { const y = [s[0] + sig * gauss(), s[1] + sig * gauss()], ok = U() < Math.min(1, f(...y) / f(...s)); rec.push([...y, ok]); if (ok) { s = y; acc++; } }
		else { const k = N % 2; if (k === 0) { const j = Math.min(n - 1, Math.max(0, Math.floor(P(s[1])))), i = cond(R, j * (n + 1), U()); if (i >= 0) s = [V(i) + (U() - 0.5) * 2 * L / n, s[1]]; } else { const i = Math.min(n - 1, Math.max(0, Math.floor(P(s[0])))), j = cond(Q, i * (n + 1), U()); if (j >= 0) s = [s[0], V(j) + (U() - 0.5) * 2 * L / n]; } acc++; }
		if (rec.length > 60) rec.shift(); path.push([...s]); if (path.length > 60) path.shift();
		N++; HX[binIdx(s[0], 40, -L, L)]++; HY[binIdx(s[1], 40, -L, L)]++;
	}
	function step() { const t = tm.ms(), want = Math.min(NMAX, Math.floor(t < 5000 ? t / 60 : 80 * Math.exp((t - 5000) / 1000))); while (N < want) step1(); draw(); return N < NMAX; }
	function draw() {
		clearCv(cv); const x = cv.x, S = 310, O = 10, X = v => O + (v + L) / (2 * L) * S, Y = v => O + S - (v + L) / (2 * L) * S;
		x.imageSmoothingEnabled = true; x.drawImage(img, O, O, S, S); x.strokeStyle = '#555'; x.strokeRect(O, O, S, S);
		x.save(); x.beginPath(); x.rect(O, O, S, S); x.clip();
		rec.forEach(([a, b, ok]) => ok ? dotAt(x, X(a), Y(b), 2.6, C.green) : crossAt(x, X(a), Y(b), 3, C.red));
		x.strokeStyle = C.orange; x.lineWidth = 1.4; x.beginPath(); path.forEach(([a, b]) => x.lineTo(X(a), Y(b))); x.stroke();
		dotAt(x, X(s[0]), Y(s[1]), 5, C.orange); x.restore();
		clearCv(mg); const f = TG2[tg].f;
		[[HX, 0, 'marginal of x_1'], [HY, 1, 'marginal of x_2']].forEach(([Hh, k, t]) => {
			const ex = new Float64Array(40);
			for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) ex[Math.floor((k === 0 ? i : j) * 40 / n)] += g[j * n + i];
			const es = ex.reduce((a, c) => a + c), ym = 1.3 * Math.max(...ex) / es, bw = 2 * L / 40;
			const top = 10 + k * 165, p = new Plot(mg, { xr: [-L, L], yr: [0, ym], l: 30, r: 8, t: top + 16, b: 330 - top - 150, yticks: [] }); p.axes(); text(mg.x, t, 34, top + 6, '#555', 12, 600);
			if (N) Hh.forEach((v, b) => { const f = Math.min(ym, v / N); mg.x.fillStyle = 'rgba(238,119,51,0.55)'; mg.x.fillRect(p.X(-L + b * bw), p.Y(f), p.X(-L + bw) - p.X(-L) - 0.6, p.Y(0) - p.Y(f)); });
			p.line(Array.from(ex, (_, b) => -L + (b + 0.5) * bw), Array.from(ex, v => v / es), C.blue, 2);
		});
		say(read, `${sep(N)} steps` + (alg === 'rw' ? ` · acceptance rate ${N ? (100 * acc / N).toFixed(0) : '–'} %` : ''));
	}
	build(); reset();
}

// ===================================================================== What goes wrong: predict, then run (a game over many targets and proposals)
const GCASES = {
	ok: ['profile · random walk σ = 0.3 km', { tg: 'prof', pr: 'rw', sig: 0.3, x0: 0.7 }, 'ok', 'The reference: the chain crosses the Elbe valley many times and the histogram matches the target.'],
	tiny: ['profile · random walk σ = 0.01 km', { tg: 'prof', pr: 'rw', sig: 0.01, x0: 0.7 }, 'one', 'With 10 m steps the valley is practically never crossed in 20 000 steps. The chain is correct in the limit, but far too slow.'],
	huge: ['profile · random walk σ = 30 km', { tg: 'prof', pr: 'rw', sig: 30, x0: 0.7 }, 'stair', 'Almost every proposal lands outside the line, where f = 0, and is rejected: long runs of repeated states.'],
	inv: ['profile · bug: ρ = min{1, f(x)/f(y)}', { tg: 'prof', pr: 'rw', sig: 0.3, x0: 0.7, bug: 'inv' }, 'low', 'The inverted ratio accepts every move to lower density. In the river (f = 0) the chain stays for ever.'],
	drop: ['profile · bug: rejections not recorded', { tg: 'prof', pr: 'rw', sig: 0.3, x0: 0.7, bug: 'drop' }, 'flat', 'Rejections happen mostly at high density (proposals from a summit lead downhill). Dropping the repeats removes weight exactly there.'],
	drift: ['profile · drift y = x + 0.1 + σε, no Hastings factor', { tg: 'prof', pr: 'drift', sig: 0.3, d: 0.1, x0: 0.7 }, 'shift', 'The proposal prefers the east and nothing compensates for it.'],
	narrow: ['profile · independent g = N(0.7, 0.2²)', { tg: 'prof', pr: 'ind', m: 0.7, s: 0.2, x0: 0.7 }, 'one', 'g almost never proposes points east of the river: the Lilienstein is practically unreachable.'],
	short: ['profile · correct, only 300 steps', { tg: 'prof', pr: 'rw', sig: 0.3, x0: 0.7, N: 300 }, 'one', 'The algorithm is correct, but 300 steps reflect the starting point, not the target.'],
	bims: ['two peaks · random walk σ = 0.5', { tg: 'bim', pr: 'rw', sig: 0.5, x0: -3 }, 'one', 'A jump across the gap of width 6 is practically never proposed.'],
	bimb: ['two peaks · random walk σ = 5', { tg: 'bim', pr: 'rw', sig: 5, x0: -3 }, 'ok', 'Large steps propose the other peak directly, and such proposals are accepted.'],
	cau: ['heavy tails · independent g = N(0, 1)', { tg: 'cau', pr: 'ind', m: 0, s: 1, x0: 0 }, 'tails', 'g has much lighter tails than the target: far-out points are almost never proposed, and once there the chain stays for a long time.'],
	geq: ['standard normal · independent g = target', { tg: 'norm', pr: 'ind', m: 0, s: 1, x0: 0 }, 'ok', 'g = π: every proposal is accepted and the states are independent.'],
	ninv: ['standard normal · bug: ρ = min{1, f(x)/f(y)}', { tg: 'norm', pr: 'rw', sig: 1, x0: 0 }, 'low', 'Moves away from the centre are always accepted: the chain drifts off into the tails.'],
	uni: ['uniform on [0, 1] · random walk σ = 0.3', { tg: 'uni', pr: 'rw', sig: 0.3, x0: 0.5 }, 'ok', 'Proposals outside [0, 1] are rejected; the repeats keep the histogram flat at the edges.'],
	expo: ['exponential · random walk σ = 1', { tg: 'exp', pr: 'rw', sig: 1, x0: 1 }, 'ok', 'Proposals below 0 are rejected; the boundary needs no special treatment.'],
	spk: ['spike on a wide base · random walk σ = 3', { tg: 'spk', pr: 'rw', sig: 3, x0: 3 }, 'stair', 'Steps of size 3 almost never land in the spike of width 0.05; once inside, almost every proposal leaves it and is rejected.'],
};
GCASES.ninv[1].bug = 'inv';
const GPRED = [['', 'predict …'], ['ok', 'the histogram matches the target'], ['one', 'only one region is sampled'], ['stair', 'the chain rarely moves (staircase trace)'], ['low', 'the chain ends up where the density is low'], ['flat', 'too little weight where the density is high'], ['shift', 'the histogram is shifted to one side'], ['tails', 'the tails are wrong']];
function fails(root, o, invalidation) {
	const top = canvas(660, 210), bot = canvas(660, 120), NB = 70; let cs = 'ok', pred = '', st = null, tm = timer(), raf = null;
	const read = h('div', { class: 'mc-read' }), setup = h('div', { class: 'mc-read' });
	const cSel = select('Case', Object.entries(GCASES).map(([k, c]) => [k, c[0]]), cs, v => { cs = v; fresh(); });
	const pSel = select('Your prediction:', GPRED, '', v => { pred = v; });
	root.append(bar(cSel, button('Random case', () => { const ks = Object.keys(GCASES).filter(k => k !== cs); cs = ks[Math.floor(U() * ks.length)]; cSel.querySelector('select').value = cs; fresh(); })),
		setup, row(top), row(bot), bar(pSel, button('▶ Run', run, 'mc-play')), read);
	invalidation.then(() => cancelAnimationFrame(raf));
	const T = () => TG1[GCASES[cs][1].tg], cfg = () => GCASES[cs][1];
	function qdens(v, x) { const c = cfg(); if (c.pr === 'ind') return Math.exp(-((v - c.m) ** 2) / (2 * c.s * c.s)); const m = x + (c.d || 0); return Math.exp(-((v - m) ** 2) / (2 * c.sig * c.sig)); }
	function fresh() {
		cancelAnimationFrame(raf); st = null; pred = ''; pSel.querySelector('select').value = '';
		const c = cfg(); say(setup, `target: <b>${T().name}</b> · proposal: <b>${c.pr === 'ind' ? `independent, y ∼ N(${c.m}, ${c.s}²)` : c.pr === 'drift' ? `y = x + ${c.d} + σε, σ = ${c.sig}` : `random walk y = x + σε, σ = ${c.sig}`}</b> · start x₀ = ${c.x0} · ${sep(c.N || 20000)} steps` + (c.bug ? ` · <b style="color:${C.red}">${c.bug === 'inv' ? 'bug: inverted ratio' : 'bug: rejections not recorded'}</b>` : ''));
		draw(); say(read, 'Look at the target and the proposal (purple), predict, then press <b>Run</b>.');
	}
	function run() {
		const c = cfg(); st = { x: c.x0, N: 0, rec: 0, acc: 0, H: new Float64Array(NB), tr: [], Nmax: c.N || 20000 }; tm.reset(); cancelAnimationFrame(raf);
		const loop = () => { const t = tm.ms(), want = Math.min(st.Nmax, Math.floor(t < 3000 ? t / 100 : 30 * Math.exp((t - 3000) / 600))); while (st.N < want) step1(); draw(); if (st.N < st.Nmax) raf = requestAnimationFrame(loop); else finish(); };
		raf = requestAnimationFrame(loop);
	}
	function step1() {
		const c = cfg(), f = T().f, x = st.x; let y, r;
		if (c.pr === 'ind') { y = c.m + c.s * gauss(); r = f(y) / f(x) * qdens(x) / qdens(y); }
		else { y = x + (c.d || 0) + c.sig * gauss(); r = c.bug === 'inv' ? f(x) / f(y) : f(y) / f(x); }
		const ok = U() < Math.min(1, r); if (ok) { st.x = y; st.acc++; } st.N++;
		if (ok || c.bug !== 'drop') { st.H[binIdx(st.x, NB, ...T().d)]++; st.rec++; st.tr.push(st.x); }
	}
	function draw() {
		const t = T(); clearCv(top); const p = new Plot(top, { xr: t.d, yr: [0, t.ymax], l: 46, r: 10, t: 10, b: 34, xlabel: 'x' }); p.axes();
		histPlot(p, st ? st.H : new Float64Array(NB), st ? st.rec : 0, NB, t.d[0], t.d[1], t.f, t.Z);
		const x0 = st ? st.x : cfg().x0, xs = Array.from({ length: 300 }, (_, i) => t.d[0] + i / 299 * (t.d[1] - t.d[0]));
		p.clip(() => p.line(xs, xs.map(v => qdens(v, x0) * 0.5 * t.ymax), C.purple, 1.5, [5, 4])); if (x0 >= t.d[0] && x0 <= t.d[1]) dotAt(top.x, p.X(x0), p.Y(0), 5, C.orange);
		clearCv(bot); const q = new Plot(bot, { xr: [0, st ? Math.max(1, st.Nmax) : 1], yr: t.d, l: 46, r: 10, t: 8, b: 30, xlabel: 'recorded state' }); q.axes();
		if (st) q.line(st.tr.map((_, i) => i), st.tr, C.orange, 1);
		if (st) say(read, `${sep(st.N)} steps · acceptance rate ${(100 * st.acc / st.N).toFixed(1)} %`);
	}
	function finish() {
		const c = GCASES[cs], good = pred === c[2];
		say(read, (pred ? `<b style="color:${good ? C.green : C.red}">${good ? 'Correct.' : 'Not quite.'}</b> ` : '') + `Outcome: ${GPRED.find(z => z[0] === c[2])[1]}. ${c[3]} <span class="mc-hint">(${sep(st.N)} steps, acceptance rate ${(100 * st.acc / st.N).toFixed(1)} %)</span>`);
	}
	fresh();
}

// ===================================================================== The search for a missing hiker (and a biased coin)
const SR = (() => {   // fixed geometry: 40 m cells, 8 sectors (2 × 4)
	const S = SMAP, W = S.w, H = S.h, km = S.cell / 1000, ok = k => S.v[k] !== 255;
	const CB = [0, 50, 100], RB = [0, 38, 75, 113, 150];
	const sector = new Uint8Array(W * H); for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) sector[j * W + i] = (j >= 113 ? 3 : j >= 75 ? 2 : j >= 38 ? 1 : 0) * 2 + (i >= 50 ? 1 : 0);
	const trailCells = []; for (let k = 0; k < W * H; k++) { const i = k % W, j = Math.floor(k / W); if (ok(k) && S.tr[k] <= 1 && i > 8 && i < W - 8 && j > 8 && j < H - 30) trailCells.push(k); }
	return { W, H, km, ok, CB, RB, sector, trailCells };
})();
function bayes(root, o, invalidation) {
	const W = SR.W, H = SR.H, sc = 1.55, pw = Math.round(W * sc), ph = Math.round(H * sc);
	let ex = 'hiker';
	const exSel = select('Example', [['hiker', 'missing hiker (map)'], ['coin', 'biased coin (simple)']], ex, v => { ex = v; show(); });
	const hk = h('div', {}), cn = h('div', {});
	root.append(bar(exSel), hk, cn);
	// ---------------- missing hiker
	const small = [0, 1, 2].map(() => canvas(pw + 6, ph + 26)), big = canvas(2 * pw + 10, 2 * ph + 10), side = h('div', { class: 'mc-read', style: 'width:250px' }), log = h('div', { class: 'mc-read' });
	const searchBtn = button('Search the most probable sector', search), ctlRoot = h('div', {});
	hk.append(row(...small), h('div', { class: 'mc-row' }, big.c, side), ctlRoot, bar(searchBtn, button('New scenario', () => { scenario(); })), log);
	const ctl = controls(ctlRoot, invalidation, { step, reset: chainReset, done: () => N >= NMAX });
	const base = document.createElement('canvas'); base.width = W; base.height = H;
	{ const x = base.getContext('2d'), id = x.createImageData(W, H); for (let k = 0; k < W * H; k++) { const v = SMAP.v[k]; id.data.set(v === 255 ? [255, 255, 255, 255] : [...demRGB(v / 254).map(c => Math.round(0.55 * c + 0.45 * 235)), 255], k * 4); } x.putImageData(id, 0, 0); }
	let start, mast, rhat, truth, prior, lik, fac, score, st, N, acc, cnt, dots, found, rounds, NMAX = 200000, tm = timer();
	const SIGM = 0.2;
	function scenario() {
		ctl.stop(); const pick = a => a[Math.floor(U() * a.length)];
		start = pick(SR.trailCells); const sx = start % W + 0.5, sy = Math.floor(start / W) + 0.5;
		prior = new Float64Array(W * H); let Z = 0;
		for (let k = 0; k < W * H; k++) if (SR.ok(k)) { const ds = Math.hypot(k % W + 0.5 - sx, Math.floor(k / W) + 0.5 - sy) * SR.km; prior[k] = (Math.exp(-SMAP.tr[k] * 10 / 40) + 0.03) * ds * Math.exp(-ds / 1.0); Z += prior[k]; }
		prior = prior.map(v => v / Z);
		let u = U(), c = 0; truth = 0; for (let k = 0; k < W * H; k++) { c += prior[k]; if (c >= u) { truth = k; break; } }
		const tx = truth % W + 0.5, ty = Math.floor(truth / W) + 0.5; let d;
		do { mast = [2 + U() * (W - 4), 2 + U() * (H - 4)]; d = Math.hypot(mast[0] - tx, mast[1] - ty) * SR.km; } while (d < 1.0 || d > 2.5);
		rhat = Math.max(0.2, d + SIGM * gauss());
		lik = new Float64Array(W * H); for (let k = 0; k < W * H; k++) { const dm = Math.hypot(k % W + 0.5 - mast[0], Math.floor(k / W) + 0.5 - mast[1]) * SR.km; lik[k] = Math.exp(-((dm - rhat) ** 2) / (2 * SIGM * SIGM)); }
		fac = new Float64Array(8).fill(1); found = false; rounds = []; update(); chainReset();
	}
	function update() { score = new Float64Array(W * H); for (let k = 0; k < W * H; k++) score[k] = prior[k] * lik[k] * fac[SR.sector[k]]; }
	function chainReset() { ctl?.stop(); st = [start % W + 0.5, Math.floor(start / W) + 0.5]; N = 0; acc = 0; cnt = new Float64Array(8); dots = []; tm.reset(); draw(); }
	const lt = (a, b) => { const i = Math.floor(a), j = Math.floor(b); if (i < 0 || j < 0 || i >= W || j >= H) return -Infinity; const v = score[j * W + i]; return v > 0 ? Math.log(v) : -Infinity; };
	function step1() { const y = [st[0] + 5 * gauss(), st[1] + 5 * gauss()]; if (Math.log(U()) < lt(...y) - lt(...st)) { st = y; acc++; } N++; cnt[SR.sector[Math.floor(st[1]) * W + Math.floor(st[0])]]++; if (N % 25 === 0 && dots.length < 4000) dots.push([...st]); }
	function step() { const want = Math.min(NMAX, Math.floor(60 * Math.exp(tm.ms() / 800))); while (N < want) step1(); draw(); return N < NMAX; }
	function search() {
		if (found || N < 20000) return;
		const k = cnt.indexOf(Math.max(...cnt)), p = cnt[k] / N, inside = SR.sector[truth] === k, hit = inside && U() < 0.8;
		rounds.push(`Round ${rounds.length + 1}: sector ${k + 1} (P ≈ ${p.toFixed(2)}): ` + (hit ? col(C.green, 'found.') : col(C.red, 'not found') + ' → its scores are multiplied by 0.2'));
		if (hit) { found = true; ctl.stop(); draw(); return; }
		fac[k] *= 0.2; update(); chainReset(); ctl.start();
	}
	function heat(cv, vals, title, rgb) {
		clearCv(cv); const x = cv.x; x.imageSmoothingEnabled = false; x.drawImage(base, 3, 22, pw, ph); let mx = 0; vals.forEach(v => (mx = Math.max(mx, v)));
		const im = document.createElement('canvas'); im.width = W; im.height = H; const ix = im.getContext('2d'), id = ix.createImageData(W, H);
		for (let k = 0; k < W * H; k++) id.data.set([...rgb, Math.round(235 * Math.pow(vals[k] / mx, 0.5))], k * 4);
		ix.putImageData(id, 0, 0); x.drawImage(im, 3, 22, pw, ph); text(x, title, 4, 9, C.ink, 12, 700);
		dotAt(x, 3 + (start % W + 0.5) * sc, 22 + (Math.floor(start / W) + 0.5) * sc, 3.5, C.green); x.fillStyle = C.blue; x.fillRect(3 + mast[0] * sc - 4, 22 + mast[1] * sc - 4, 8, 8);
	}
	function draw() {
		if (ex !== 'hiker') return;
		heat(small[0], prior, 'prior', [170, 51, 119]); heat(small[1], lik, 'likelihood (ring)', [68, 119, 170]); heat(small[2], score, 'score = prior × likelihood' + (fac.some(v => v < 1) ? ' × search' : ''), [238, 119, 51]);
		clearCv(big); const x = big.x, S2 = 2 * sc, O = 5; x.imageSmoothingEnabled = false; x.drawImage(base, O, O, W * S2, H * S2);
		SMAP.lines.forEach(l => { x.strokeStyle = 'rgba(90,70,40,0.3)'; x.lineWidth = 0.7; x.beginPath(); for (let k = 0; k < l.length; k += 2) x.lineTo(O + l[k] * S2, O + l[k + 1] * S2); x.stroke(); });
		for (let s_ = 0; s_ < 8; s_++) { const ci = s_ % 2, rj = s_ >> 1, X0 = O + SR.CB[ci] * S2, Y0 = O + SR.RB[rj] * S2, Wd = (SR.CB[ci + 1] - SR.CB[ci]) * S2, Hd = (SR.RB[rj + 1] - SR.RB[rj]) * S2;
			if (fac[s_] < 1) { x.fillStyle = 'rgba(204,51,17,0.08)'; x.fillRect(X0, Y0, Wd, Hd); }
			x.strokeStyle = 'rgba(30,30,30,0.55)'; x.lineWidth = 1; x.strokeRect(X0, Y0, Wd, Hd); haloText(x, String(s_ + 1), X0 + 6, Y0 + 12, C.ink, 14, 700);
			if (N) haloText(x, (cnt[s_] / N).toFixed(2), X0 + Wd - 6, Y0 + 12, C.orange, 12.5, 700, 'right'); }
		dots.forEach(([a, b]) => dotAt(x, O + a * S2, O + b * S2, 1.4, 'rgba(238,119,51,0.55)')); if (N) dotAt(x, O + st[0] * S2, O + st[1] * S2, 4.5, C.orange);
		const lab = (t, px, py, cc) => { const r = px > O + W * S2 * 0.7; haloText(x, t, px + (r ? -9 : 9), py, cc, 11.5, 700, r ? 'right' : 'left'); };
		dotAt(x, O + (start % W + 0.5) * S2, O + (Math.floor(start / W) + 0.5) * S2, 5, C.green); lab('last seen', O + (start % W + 0.5) * S2, O + (Math.floor(start / W) + 0.5) * S2, C.green);
		x.fillStyle = C.blue; x.fillRect(O + mast[0] * S2 - 5, O + mast[1] * S2 - 5, 9, 9); lab('mast', O + mast[0] * S2, O + mast[1] * S2, C.blue);
		if (found) { const tx = O + (truth % W + 0.5) * S2, ty = O + (Math.floor(truth / W) + 0.5) * S2; crossAt(x, tx, ty, 7, C.red); lab('hiker', tx, ty, C.red); }
		x.fillStyle = C.ink; x.fillRect(O + W * S2 - 70, O + H * S2 - 12, 1 / SR.km * S2, 3); haloText(x, '1 km', O + W * S2 - 70, O + H * S2 - 22, C.ink, 10.5, 600);
		const best = N ? cnt.indexOf(Math.max(...cnt)) : -1;
		say(side, `<div>distance reported: <b>${rhat.toFixed(2)} km</b> ± ${SIGM} km</div><table class="kt"><tr><th>sector</th><th>probability</th></tr>` +
			Array.from({ length: 8 }, (_, s_) => `<tr${s_ === best ? ' style="background:#fde9d6"' : ''}><th>${s_ + 1}</th><td>${N ? (cnt[s_] / N).toFixed(3) : '–'}</td></tr>`).join('') +
			`</table><div class="mc-hint">fraction of the ${sep(N)} states of the chain in each sector</div>`);
		say(log, rounds.length ? rounds.map(r => `<div>${r}</div>`).join('') : '<div class="mc-hint">Run the chain, then search the most probable sector.</div>');
		searchBtn.disabled = found || N < 20000;
	}
	// ---------------- biased coin: toss, prior / likelihood / posterior, then Metropolis–Hastings
	const tossCv = canvas(656, 110), pls = [0, 1, 2].map(() => canvas(216, 150)), hcv = canvas(326, 190), tcv = canvas(326, 190), cread = h('div', { class: 'mc-read' }), cctl = h('div', {});
	let nT = 30, theta, tosses = [], tossing = null, kH = 0, cx, cN, cacc, cS, ctr, ctm = timer(), reveal = false; const CMAX = 30000;
	cn.append(bar(slider('number of tosses n =', 5, 200, 5, nT, v => { nT = v; }), button('Toss the coin', toss), button('New coin', () => { newCoin(); }), button('Reveal θ', () => { reveal = true; cdraw(); })),
		row(tossCv), row(...pls), row(hcv, tcv), cctl, cread);
	const cc = controls(cctl, invalidation, { step: cstep, reset: creset, done: () => cN >= CMAX });
	invalidation.then(() => clearInterval(tossing));
	const lpost = t => (t > 0 && t < 1 ? kH * Math.log(t) + (tosses.length - kH) * Math.log(1 - t) : -Infinity);
	function newCoin() { clearInterval(tossing); tossing = null; cc.stop(); theta = U() < 0.35 ? 0.5 : 0.1 + 0.8 * U(); tosses = []; kH = 0; reveal = false; creset(); }
	function toss() {
		clearInterval(tossing); cc.stop(); tosses = []; kH = 0; creset();
		tossing = setInterval(() => { const hd = U() < theta; tosses.push(hd); kH += hd; if (tosses.length >= nT) { clearInterval(tossing); tossing = null; } creset(); }, Math.max(15, 1500 / nT));
	}
	function creset() { cc?.stop(); cx = 0.5; cN = 0; cacc = 0; cS = []; ctr = []; ctm.reset(); cdraw(); }
	function cstep1() { const y = cx + 0.1 * gauss(); if (Math.log(U()) < lpost(y) - lpost(cx)) { cx = y; cacc++; } cN++; cS.push(cx); if (cN % 10 === 0) ctr.push([cN, cx]); }
	function cstep() { if (!tosses.length || tossing) return false; const want = Math.min(CMAX, Math.floor(30 * Math.exp(ctm.ms() / 700))); while (cN < want) cstep1(); cdraw(); return cN < CMAX; }
	function curve(cv, f, title, colr) {
		clearCv(cv); const xs = Array.from({ length: 201 }, (_, i) => i / 200), ys = xs.map(f), m = Math.max(...ys) || 1;
		const p = new Plot(cv, { xr: [0, 1], yr: [0, 1.15], l: 14, r: 8, t: 22, b: 30, xlabel: 'θ', yticks: [] }); p.axes(); text(cv.x, title, 16, 9, C.ink, 12, 700);
		cv.x.globalAlpha = 0.2; cv.x.fillStyle = colr; cv.x.beginPath(); cv.x.moveTo(p.X(0), p.Y(0)); xs.forEach((t, i) => cv.x.lineTo(p.X(t), p.Y(ys[i] / m))); cv.x.lineTo(p.X(1), p.Y(0)); cv.x.fill(); cv.x.globalAlpha = 1;
		p.line(xs, ys.map(v => v / m), colr, 2); p.line([0.5, 0.5], [0, 1.1], '#999', 1, [3, 3]);
		if (reveal) p.line([theta, theta], [0, 1.1], C.red, 1.5);
	}
	function cdraw() {
		if (ex !== 'coin') return;
		clearCv(tossCv); const x = tossCv.x, n = tosses.length, R = nT > 100 ? 6 : nT > 50 ? 8 : 11, D = 2 * R + 4, per = Math.min(nT, Math.floor(640 / D)), rows = Math.ceil(nT / per), x0 = (656 - per * D) / 2, y0 = (110 - rows * D) / 2;
		tosses.forEach((hd, i) => { const cxp = x0 + (i % per) * D + R + 2, cyp = y0 + Math.floor(i / per) * D + R + 2;
			x.beginPath(); x.arc(cxp, cyp, R, 0, 2 * Math.PI); x.fillStyle = hd ? '#e8c547' : '#fff'; x.fill(); x.lineWidth = i === n - 1 ? 2 : 1.3; x.strokeStyle = i === n - 1 ? C.red : '#999'; x.stroke();
			if (R >= 8) text(x, hd ? 'H' : 'T', cxp, cyp + 0.5, '#333', R >= 11 ? 11 : 9, 700, 'center'); });
		if (!n) text(x, 'Choose n and press “Toss the coin”.', 328, 55, '#888', 13, 600, 'center');
		const mode_ = n ? Math.min(0.999, Math.max(0.001, kH / n)) : 0.5, L = t => (n ? Math.exp(lpost(t) - lpost(mode_)) : 1);
		curve(pls[0], () => 1, 'prior p(θ)', '#888888'); curve(pls[1], L, 'likelihood p(D | θ)', C.purple); curve(pls[2], L, 'posterior ∝ prior × likelihood', C.blue);
		clearCv(hcv); const ph = new Plot(hcv, { xr: [0, 1], yr: [0, 1], l: 14, r: 8, t: 22, b: 30, xlabel: 'θ', yticks: [] }); ph.axes(); text(hcv.x, 'histogram of the chain', 16, 9, C.ink, 12, 700);
		if (cN) { const NB = 50, Hh = new Float64Array(NB); cS.forEach(v => Hh[binIdx(v, NB, 0, 1)]++); const m = Math.max(...Hh);
			Hh.forEach((v, b_) => { hcv.x.fillStyle = 'rgba(238,119,51,0.6)'; hcv.x.fillRect(ph.X(b_ / NB), ph.Y(v / m), ph.X(1 / NB) - ph.X(0) - 0.5, ph.Y(0) - ph.Y(v / m)); }); }
		ph.line([0.5, 0.5], [0, 1], '#999', 1, [3, 3]); if (reveal) ph.line([theta, theta], [0, 1], C.red, 1.5);
		clearCv(tcv); const pt = new Plot(tcv, { xr: [0, Math.max(1000, cN)], yr: [0, 1], l: 34, r: 22, t: 22, b: 30, xlabel: 'iteration' }); pt.axes(); text(tcv.x, 'trace of θ', 36, 9, C.ink, 12, 700);
		pt.line([0, Math.max(1000, cN)], [0.5, 0.5], '#999', 1, [3, 3]); if (ctr.length) pt.line(ctr.map(z => z[0]), ctr.map(z => z[1]), C.orange, 1);
		let out = `<div>${n} tosses, <b>${kH}</b> heads` + (tossing ? ' …' : '') + (reveal ? ` · true θ = <b style="color:${C.red}">${theta.toFixed(2)}</b>` + (theta === 0.5 ? ' (fair)' : '') : '') + '</div>';
		if (cN > 1000) {
			const sv = cS.slice(Math.floor(cN / 10)).sort((a, b_) => a - b_), q = p_ => sv[Math.floor(p_ * (sv.length - 1))], lo = q(0.025), hi = q(0.975), mean = sv.reduce((a, b_) => a + b_) / sv.length, pH = sv.filter(v => v > 0.5).length / sv.length;
			const verdict = lo > 0.5 ? col(C.red, 'biased towards heads') : hi < 0.5 ? col(C.red, 'biased towards tails') : col(C.green, 'no evidence of a bias');
			out += `<div>${sep(cN)} iterations · acceptance rate ${(100 * cacc / cN).toFixed(0)} % · posterior mean <b>${mean.toFixed(3)}</b> · 95 % interval <b>[${lo.toFixed(2)}, ${hi.toFixed(2)}]</b> · P(θ > 0.5 | D) = <b>${pH.toFixed(3)}</b></div><div>verdict: <b>${verdict}</b> (the 95 % interval ${lo > 0.5 || hi < 0.5 ? 'excludes' : 'contains'} 0.5)</div>`;
		} else if (n && !tossing) out += '<div class="mc-hint">Run the chain (▶) to sample the posterior.</div>';
		say(cread, out);
	}
	function show() { o.setCase?.(ex); hk.style.display = ex === 'hiker' ? '' : 'none'; cn.style.display = ex === 'coin' ? '' : 'none'; if (ex === 'hiker') draw(); else cdraw(); }
	scenario(); newCoin(); show();
}

return { terrain, naive, flow, metro, hastings, markets, lab1d, lab2d, fails, bayes };
})();

"""
end;

# ╔═╡ f2e0b72f-a861-5b9e-a7fe-a822be413410
mc_library()

# ╔═╡ f8ec021c-91e8-5028-b07b-3bfce7a9c7b8
widget("terrain"; caption = md"**Figure 1.** Left: the line on the terrain. Right: the height ``f(x)`` above the Elbe, the unnormalised target. Move the mouse over the profile. Heights: Geodaten Sachsen (GeoSN), DGM1.")

# ╔═╡ 25570e77-bab5-510f-ace1-c4a629a9a0a9
widget("naive"; caption = md"**Figure 2.** Histogram of the samples (orange) against the target ``\pi`` (blue).")

# ╔═╡ 536a8cba-c25f-52de-bc69-d62397a7495a
widget("flow"; caption = md"**Figure 3.** Probability flows between two positions ``\textcolor{#EE7733}{x}`` and ``\textcolor{#AA3377}{y}``; the width of each arrow is proportional to the flow. Click the profile to move ``x`` and ``y``, and switch the transition rule.")

# ╔═╡ b9f062c4-3a8a-50fd-ad65-66dd7f2ba562
widget("metro"; caption = md"**Figure 4.** Metropolis algorithm. Top: target (blue), histogram of the recorded states (orange), current state ``\textcolor{#EE7733}{x}``, proposal ``\textcolor{#AA3377}{y}`` and proposal density (purple). Bottom: the last step in the pseudocode. Use *One step* to follow single steps.")

# ╔═╡ 0952a6d9-f669-5a92-ac3f-0b256e5de6d6
widget("hastings"; caption = md"**Figure 5.** Independent proposals from the map ``g`` (purple, dashed), without and with the Hastings factor.")

# ╔═╡ 6a6b11f5-bac6-5bdf-add0-c850db35355e
widget("markets"; cases = [
	"disc" => md"**Figure 6.** The market she is at (orange), the proposal (purple), and the fraction of evenings at each market against ``\pi`` (blue). *Transition matrix*: click an entry to see how it is obtained from ``q`` and ``\rho``.",
	"cont" => md"**Figure 6.** Height os the valley, divided into 60 cells, with a discretised normal random-walk proposal. Left: the transition matrix ``P``, darker for larger ``P(i \to j)``, with the staying probabilities on the diagonal (red); the gap in the middle is the Elbe valley, where ``f \approx 0``. Click an entry to see ``q \cdot \rho`` and the detailed-balance check with its mirror entry (green). Right: ▶ runs the chain; the fraction of steps in each cell approaches ``\pi``."])

# ╔═╡ 5322477c-da57-589d-8440-b8d1836fb966
widget("lab1d"; caption = md"**Figure 7.** Metropolis–Hastings in one dimension: choose a target, a proposal and the step size. The lag-1 correlation measures how similar successive states are.")

# ╔═╡ 4bec4e4f-bcea-511a-83fc-dc61e68d0fce
widget("lab2d"; caption = md"**Figure 8.** Two dimensions: random-walk Metropolis and the Gibbs sampler. Left: target, recent proposals (green accepted, red rejected), path of the chain. Right: histograms of the coordinates against the exact marginals.")

# ╔═╡ 3b3d20f1-d1a4-5ce4-b646-ef7631703248
widget("bayes"; cases = [
	"hiker" => md"**Figure 9.** Top: prior, likelihood and score. Bottom: the states of the chain (orange) on the terrain with trails, the 8 sectors with their estimated probabilities, the place where the hiker was last seen (green) and the mast (blue). Run the chain, then search. Terrain: GeoSN DGM1; trails: © OpenStreetMap contributors.",
	"coin" => md"**Figure 9.** Choose ``n`` and toss the coin (H gold, T white; the newest toss is outlined in red). Middle: prior, likelihood and posterior; the dashed line marks ``\theta = 0.5``. Bottom: histogram and trace of the Metropolis–Hastings chain. The verdict uses the central 95 % of the chain; *Reveal θ* marks the true value in red."])

# ╔═╡ 6b12012f-a0cc-5ff9-ace2-5e622036d05c
widget("fails"; caption = md"**Figure 10.** Predict, then run. *Random case* picks a case at random.")

# ╔═╡ a2251216-009d-5424-b3ec-3169ebecff66
# Questions: multiple choice, numeric answer, hidden answer, fill-in, true/false, and checks of code tasks
begin
	function mcq(question, options::Pair...; correct::Int, head = "Question")
		opts = join("<div class=\"quiz-opt\" data-i=\"$(i)\"><span class=\"quiz-key\">$('A' + i - 1)</span><span>$(tohtml(o[1]))</span></div>" for (i, o) in enumerate(options))
		fbs = join("<div class=\"quiz-fb $(i == correct ? "yes" : "no")\" data-i=\"$(i)\" style=\"display:none\"><b>$(i == correct ? "Correct." : "Not quite.")</b> $(tohtml(o[2]))</div>" for (i, o) in enumerate(options))
		HTML("""<div class="quiz"><div class="quiz-head">$(head)</div><div class="quiz-q">$(tohtml(question))</div>$(opts)$(fbs)
		<script>
		const root = currentScript.parentElement;
		root.querySelectorAll(".quiz-opt").forEach(o => o.onclick = () => {
			root.querySelectorAll(".quiz-fb").forEach(f => f.style.display = f.dataset.i === o.dataset.i ? "block" : "none");
			root.querySelectorAll(".quiz-opt").forEach(x => x.classList.remove("right", "wrong"));
			o.classList.add(+o.dataset.i === $(correct) ? "right" : "wrong");
		});
		</script></div>""")
	end

	# numeric answer: accepts expressions such as 3/4, 2*pi, sqrt(2), exp(-1)
	function numq(question, answer::Real; rtol = 0.02, why = md"", head = "Question")
		HTML("""<div class="quiz"><div class="quiz-head">$(head)</div><div class="quiz-q">$(tohtml(question))</div>
		<div class="quiz-num"><input placeholder="your answer" size="14"> <button class="chk">Check</button> <button class="ans" style="display:none">Show the answer</button></div>
		<div class="quiz-fb no" style="display:none"></div><div class="quiz-fb yes" style="display:none"><b>Correct.</b> $(tohtml(why))</div>
		<script>
		const root = currentScript.parentElement, ans = $(Float64(answer)), inp = root.querySelector("input");
		const [no, yes] = root.querySelectorAll(".quiz-fb"), show = root.querySelector(".ans");
		let tries = 0;
		function value(s) {
			s = s.trim().replace(/−/g, "-").replace(/π/g, "pi").replace(/\\^/g, "**").replace(/,/g, ".");
			if (/[^0-9+\\-*/().eE\\s]/.test(s.replace(/pi|sqrt|exp|ln|log/g, ""))) return NaN;
			try { return Function("return " + s.replace(/pi/g, "Math.PI").replace(/sqrt|exp/g, "Math.\$&").replace(/ln|log/g, "Math.log"))(); } catch (e) { return NaN; }
		}
		function check() {
			const v = value(inp.value); tries++;
			const ok = Math.abs(v - ans) <= $(Float64(rtol)) * Math.abs(ans);
			no.style.display = ok ? "none" : "block"; yes.style.display = ok ? "block" : "none";
			no.textContent = !isFinite(v) ? "This is not a number. Examples: 0.75, 3/4, 2*pi." : (v > ans ? "Too high." : "Too low.") + (tries > 1 ? " Check the reasoning." : " Try again.");
			show.style.display = ok || tries < 2 ? "none" : "inline-block";
		}
		root.querySelector(".chk").onclick = check;
		inp.addEventListener("keydown", e => { e.stopPropagation(); if (e.key === "Enter") check(); });
		show.onclick = () => { no.style.display = "none"; yes.style.display = "block"; yes.querySelector("b").textContent = "Answer: " + +ans.toPrecision(6) + "."; };
		</script></div>""")
	end

	# a question with its answer in a hint box, which stays blurred until it is clicked
	written(question, answer; head = "Practice question") = Markdown.MD(Markdown.parse("**$(head).**"), question, Markdown.Admonition("hint", "Answer", Any[answer]))

	# run the student's code: missing if not done yet, the error text if it fails
	tryrun(f) = try
		r = f(); any(ismissing, r isa Union{Tuple, AbstractArray} ? r : (r,)) ? missing : r
	catch e
		ErrorException(first(sprint(showerror, e), 300))
	end
	function check(result, good, ok_msg, bad_msg; hint = md"")
		box(kind, title, body) = Markdown.MD(Markdown.Admonition(kind, title, Any[body]))
		result === missing && return box("warning", "No answer yet", md"Complete the function above; the check runs as soon as it returns a value.")
		result isa ErrorException && return box("danger", "Not yet: the code stops with an error", Markdown.Code(result.msg))
		good ? box("correct", "Correct", ok_msg) : Markdown.MD(box("danger", "Not yet", bad_msg), box("hint", "Hint", hint))
	end

	# a fill-in: "{{a¦*b¦c}}" in a line becomes a drop-down menu whose correct option is marked by *; code = true sets the lines as pseudocode
	function fillin(question, lines::Vector{String}; head = "Fill in", code = true, title = "")
		k = 0
		function blank(m)
			k += 1
			opts = split(chop(m; head = 2, tail = 2), "¦")
			ok = findfirst(o -> startswith(o, "*"), opts)
			"<select data-ok=\"$(ok)\"><option value=\"0\">…</option>" * join("<option value=\"$(i)\">$(xesc(lstrip(o, '*')))</option>" for (i, o) in enumerate(opts)) * "</select>"
		end
		fill(l) = replace(xesc(l), r"\{\{[^}]*\}\}" => blank)
		body = code ? "<div class=\"pc\">" * (title == "" ? "" : "<div class=\"pc-head\">$(xesc(title))</div>") *
			join("<div class=\"pc-ln\"><span class=\"pc-no\">$(i)</span><code>$(fill(l))</code></div>" for (i, l) in enumerate(lines)) * "</div>" :
			"<ol class=\"fill-list\">" * join("<li>$(fill(l))</li>" for l in lines) * "</ol>"
		HTML("""<div class="fill"><div class="quiz-head">$(head)</div><div class="quiz-q">$(tohtml(question))</div>$(body)
		<div class="fill-bar"><button>Check</button><span class="fill-msg"></span></div>
		<script>
		const root = currentScript.parentElement, sel = [...root.querySelectorAll("select")], msg = root.querySelector(".fill-msg");
		sel.forEach(s => s.addEventListener("keydown", e => e.stopPropagation()));
		root.querySelector("button").onclick = () => {
			let good = 0;
			sel.forEach(s => { const ok = s.value === s.dataset.ok; good += ok; s.classList.toggle("right", ok); s.classList.toggle("wrong", !ok); });
			msg.innerHTML = good === sel.length ? "<b style='color:#228833'>All correct.</b>" : "<b style='color:#CC3311'>" + good + " of " + sel.length + " correct.</b> The red menus need another look.";
		};
		</script></div>""")
	end

	# true or false: each statement is a pair  statement => (true/false, explanation)
	function tfq(question, items::Pair...; head = "True or false?")
		rows = join("""<div class="tf-row" data-a="$(it[2][1])"><div class="tf-s">$(tohtml(it[1]))</div><div class="tf-b"><button data-v="true">true</button><button data-v="false">false</button></div><div class="tf-fb" style="display:none">$(tohtml(it[2][2]))</div></div>""" for it in items)
		HTML("""<div class="quiz"><div class="quiz-head">$(head)</div><div class="quiz-q">$(tohtml(question))</div>$(rows)
		<script>
		currentScript.parentElement.querySelectorAll(".tf-row").forEach(r => r.querySelectorAll("button").forEach(b => b.onclick = () => {
			const ok = b.dataset.v === r.dataset.a; r.classList.toggle("right", ok); r.classList.toggle("wrong", !ok);
			const fb = r.querySelector(".tf-fb"); fb.style.display = "block";
			fb.dataset.v = ok ? "Correct." : "Not quite.";
		}));
		</script></div>""")
	end
end;

# ╔═╡ c57361e0-0e65-5d35-a3f6-52b3bdbcec58
numq(md"By which factor must the sample density at the summit of the Lilienstein (``f \approx 296`` m) exceed that on the plateau of the Königstein (``f \approx 246`` m)?", 296 / 246; rtol = 0.03,
	why = md"``\pi(x)/\pi(x') = f(x)/f(x') \approx 1.20``. Ratios of ``\pi`` do not involve ``C``.", head = "Question 1.1")

# ╔═╡ e57baa5f-d2dd-5703-8d63-930b36800642
written(md"For each strategy A–D, state the distribution to which the histogram converges, and explain why it differs from ``\pi``.",
	md"""
- **A** converges to the uniform distribution on ``[0, L]``. The heights ``f(x)`` are never used.
- **B** converges to a point mass at the nearest local maximum of ``f``. Since only uphill moves are made, the chain climbs and then stays: this is optimisation, not sampling.
- **C** converges to the uniform distribution on the set ``\{x : f(x) > 150\ \text{m}\}``.
- **D** converges to the uniform distribution on ``[0, L]``. A symmetric random walk on an interval spends equal time everywhere, because every move is accepted regardless of ``f``.
""";
	head = "Task 2.1")

# ╔═╡ e14c116b-569b-5e95-9340-d061d6c860f9
tfq(md"Decide.",
	md"Detailed balance is necessary for ``\pi`` to be stationary." => (false, md"It is sufficient. Global balance (6.2) can hold without it."),
	md"A chain that satisfies detailed balance with respect to ``\pi`` converges to ``\pi`` from every starting point." => (false, md"It must also be irreducible and aperiodic."))

# ╔═╡ 66edec9b-4883-549d-91f2-f95842ad6a30
written(md"Run Figure 4 to the end with ``k = 1``, then with ``k = 1000`` and ``k = 0.001``. Compare the traces and explain.",
	md"The traces are identical. The algorithm uses ``f`` only through ``f(y)/f(x)``, and ``kf(y)/(kf(x)) = f(y)/f(x)``. Any constant factor, in particular the unknown ``C``, has no influence.";
	head = "Task 5.1")

# ╔═╡ 11b7c89e-11f5-597e-8ac3-d4fb28f4fcdc
numq(md"How many random numbers does the chain in Figure 4 use for 20 000 steps?", 40000; rtol = 0.0001,
	why = md"Two per step: ``\varepsilon`` for the proposal and ``v`` for the decision.", head = "Question 5.2")

# ╔═╡ 1a0848f4-a9a4-57ef-b484-9cf90815e5b3
numq(md"At ``x`` with ``f(x) = 240`` m the proposal is ``y`` with ``f(y) = 60`` m. Compute ``\rho``.", 0.25; rtol = 0.001,
	why = md"``\min\{1, 60/240\} = 0.25``.", head = "Question 5.3")

# ╔═╡ bf808ad8-af44-56f9-823a-d0b9aa45f140
tfq(md"Decide.",
	md"``\rho`` can exceed 1." => (false, md"It is a probability: the minimum with 1 caps it."),
	md"A proposal with ``f(y) = 0`` is always rejected." => (true, md"``\rho = 0``."))

# ╔═╡ 5ffda40c-ae49-53a5-adb7-d682d665e95a
fillin(md"Complete the Metropolis algorithm.", [
	"input: unnormalised target f, start x₀, step size σ, number of steps N",
	"x = x₀",
	"for k = 1, …, N",
	"    draw ε ∼ N(0, 1);   y = {{x · σε¦*x + σε¦σε¦x − f(x)}}",
	"    ρ = min{1, {{f(x)/f(y)¦*f(y)/f(x)¦f(y)¦y/x}}}",
	"    draw v ∼ U(0, 1)",
	"    if v < ρ:  x = {{*y¦x¦ρ}}",
	"    record {{y¦*x¦ρ}}       # also after a rejection",
]; head = "Fill-in 5.4", title = "Metropolis")

# ╔═╡ 621ad256-0d2a-5876-bdfb-87be83b3fefd
mcq(md"Without the Hastings factor, which part of the profile is over-represented in Figure 5?",
	md"The Königstein side." => md"Correct: ``g`` proposes it three times as often as the Lilienstein side, and nothing compensates for it.",
	md"The Lilienstein side." => md"``g`` puts only 25 % of its mass there.",
	md"The Elbe valley." => md"Proposals in the valley have ``f \approx 0`` and are rejected.",
	md"Neither; the histogram is correct." => md"Compare the histogram with the target.";
	correct = 1, head = "Question 6.1")

# ╔═╡ dfb6acb1-693b-504c-9da6-2e92762975da
fillin(md"Complete the acceptance probability.", [
	"ρ = min{1, f(y) · {{q(y | x)¦*q(x | y)¦g(y)}} / ( f(x) · {{*q(y | x)¦q(x | y)¦g(x)}} )}",
	"symmetric proposal: the second factor equals {{0¦*1¦ρ}}",
	"independent proposal q(y | x) = g(y):  ρ = min{1, f(y) g(x) / ( f(x) · {{g(x)¦*g(y)¦f(y)}} )}",
]; head = "Fill-in 7.1", code = false)

# ╔═╡ c1745c6f-3a83-5c94-95e8-a084ecea5c18
tfq(md"Decide.",
	md"The stationary distribution depends on the choice of ``q``." => (false, md"Detailed balance with respect to ``\pi`` holds for every ``q``; ``q`` affects only the speed."),
	md"Metropolis–Hastings needs the constant ``C``." => (false, md"``C`` cancels in ``f(y)/f(x)``."))

# ╔═╡ edef0bb8-5036-5343-aacb-7033092323d1
mcq(md"Which market does she leave most often?",
	md"Pirna" => md"From Pirna, half of the proposals lead beyond the end and the other half to the smaller Wehlen.",
	md"Kurort Rathen" => md"Correct. Both neighbours are larger, so every proposal is accepted: she never stays two evenings in a row.",
	md"Königstein" => md"Both neighbours are smaller; most proposals are rejected.",
	md"Bad Schandau" => md"Half of the proposals lead beyond the end.";
	correct = 2, head = "Question 8.3")

# ╔═╡ 2b466f0d-a580-5d71-9076-015836e9c5d3
written(md"Verify detailed balance for the pair Königstein–Bad Schandau.",
	md"``\pi_K P_{KB} = \frac{70}{175}\cdot\tfrac12\cdot\frac{25}{70} = \frac{12.5}{175}``, ``\pi_B P_{BK} = \frac{25}{175}\cdot\tfrac12\cdot 1 = \frac{12.5}{175}``.";
	head = "Task 8.4")

# ╔═╡ eacce52f-028d-5377-862b-5e2b5331e339
written(md"(a) *Standard normal*, random walk: compare ``\sigma = 0.1``, ``2.4`` and ``25``.\
(b) *Two separated peaks*: why does ``\sigma = 0.5`` fail while ``\sigma = 5`` succeeds?\
(c) *Random walk with drift*: remove the Hastings factor and describe the histogram.",
	md"(a) About 97 %, 44 % and 5 % acceptance. (b) A jump across the gap of width 6 is practically never proposed with ``\sigma = 0.5``. (c) The histogram shifts in the direction of the drift.";
	head = "Task 9.1")

# ╔═╡ 1b9e919f-82c1-5f8f-887a-c88f967f1928
written(md"On the correlated normal, compare the paths of the Gibbs sampler and of random-walk Metropolis with ``\sigma = 0.5``. Which one moves faster along the ridge, and why?",
	md"Random-walk Metropolis. The Gibbs sampler moves parallel to the axes, and across a narrow diagonal ridge each such move is short, so it zig-zags. Metropolis proposes in every direction, including along the ridge.";
	head = "Task 9.2")

# ╔═╡ 779eed1b-ea94-5944-a687-ebf0b793b7a8
mcq(md"Suppose every score on the map were multiplied by 10. What changes?",
	md"The probabilities of the sectors." => md"No: each is a share of the total, and both are multiplied by 10.",
	md"The acceptance probabilities of the chain." => md"No: the factor cancels in the ratio.",
	md"Nothing that the search depends on." => md"Correct. Only relative scores matter.",
	md"The sector that is searched first." => md"No: it depends only on ratios.";
	correct = 3, head = "Question 10.2")

# ╔═╡ 18a128da-b9f4-5e1d-b61e-63b7976a1efa
written(md"State the detailed balance condition and show that it implies stationarity.",
	md"``\pi(x)P(y \mid x) = \pi(y)P(x \mid y)``. Integrating over ``x``: ``\int \pi(x)P(y \mid x)\,dx = \pi(y)\int P(x \mid y)\,dx = \pi(y)``.";
	head = "Practice question 1")

# ╔═╡ fe5c995a-e4c9-5195-a92d-41fec3c706c6
written(md"Derive the Metropolis–Hastings acceptance probability from detailed balance.",
	md"Detailed balance for ``x \ne y``: ``\pi(x)q(y \mid x)\rho(y \mid x) = \pi(y)q(x \mid y)\rho(x \mid y)``. Accept the less frequent move always: ``\rho(y \mid x) = \min\{1, \pi(y)q(x \mid y)/(\pi(x)q(y \mid x))\}``; replacing ``\pi`` by ``f`` leaves the ratio unchanged.";
	head = "Practice question 2")

# ╔═╡ 3d6ecd14-e5c3-53c7-a0d5-28733c9f9df9
written(md"Why must a rejected proposal be recorded as a repetition of the current state?",
	md"The repetition is the probability ``1 - a(x)`` of staying, which is part of the transition kernel. Without it the chain spends too little time where many proposals are rejected, typically at high density, and the samples no longer follow ``\pi``.";
	head = "Practice question 3")

# ╔═╡ 7f79b4f4-0149-5c23-a509-792fc88d96a5
written(md"A random-walk chain has an acceptance rate of 99 %. Is this good?",
	md"No. The steps are too small; the chain moves slowly. Increase ``\sigma``.";
	head = "Practice question 4")

# ╔═╡ 0ac0aa6f-97ce-5908-b38c-afcb00fc63c9
written(md"Explain prior, likelihood and posterior, and why Metropolis–Hastings does not need the normalising constant of the posterior.",
	md"The prior describes knowledge before the data, the likelihood the probability of the data for a given parameter, the posterior ``\propto`` likelihood × prior the knowledge after the data. Metropolis–Hastings uses ratios of likelihood × prior, in which the constant cancels.";
	head = "Practice question 5")

# ╔═╡ b49e969e-c5f7-530a-bab8-2f36ce395bd8
written(md"Show that the Gibbs sampler is a special case of Metropolis–Hastings.",
	md"With ``q(y \mid x) = \pi(y_i \mid x_{-i})``, ``y_{-i} = x_{-i}``: ``\pi(y)q(x \mid y) = \pi(x_{-i})\pi(y_i \mid x_{-i})\pi(x_i \mid x_{-i}) = \pi(x)q(y \mid x)``, so ``\rho = 1``.";
	head = "Practice question 6")

# ╔═╡ db8d54f8-1522-56cd-91a5-d0f988fc18d7
# Code tasks: checks on the standard normal target f(x) = exp(−x²/2), whose mean is 0 and variance 1
begin
	f_normal(x) = exp(-x^2 / 2)

	function check_metropolis(metropolis)
		xs = tryrun(() -> (Random.seed!(1); metropolis(f_normal, 0.0, 2.4, 100_000)))
		xs isa AbstractVector || return check(xs, false, md"", md"")
		n, v = length(xs), var(xs)
		check(xs, n == 100_000 && abs(v - 1) < 0.05,
			Markdown.parse("One state per step (``N = 100\\,000``) and variance $(fmt(v)), as for the target (variance 1)."),
			Markdown.parse("The chain has $(n) states for ``N = 100\\,000`` steps, and its variance is $(fmt(v)) instead of 1."),
			hint = md"What must be recorded when a proposal is rejected?")
	end

	function check_independent(independent_mh)
		xs = tryrun(() -> (Random.seed!(2); independent_mh(f_normal, 0.0, 200_000)))
		xs isa AbstractVector || return check(xs, false, md"", md"")
		m, v = mean(xs), var(xs)
		check(xs, abs(m) < 0.05 && abs(v - 1) < 0.06,
			Markdown.parse("Mean $(fmt(m)) and variance $(fmt(v)), as for the target (0 and 1)."),
			Markdown.parse("Mean $(fmt(m)) and variance $(fmt(v)) instead of 0 and 1."),
			hint = md"Compare the factor with ``g(x)/g(y)`` in (6.26).")
	end
end;

# ╔═╡ 8b406888-7fb7-5199-9d84-04abccdc4dc6
check_metropolis(metropolis)

# ╔═╡ 56be122b-e948-5c8f-bd51-9502618d44e5
check_independent(independent_mh)

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
Markdown = "d6f4376e-aef5-505a-96c1-9c027394607a"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[compat]
PlutoUI = "~0.7.84"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.13.4"
manifest_format = "2.1"
project_hash = "9a54008f5195f4fdec6fcb0fdb01b1b2a43a7f9a"

[[deps.AbstractPlutoDingetjes]]
git-tree-sha1 = "e71ee7b4aa06b045259a7d6101e1cb45ad140bce"
registries = "General"
uuid = "6e696c72-6542-2067-7265-42206c756150"
version = "1.4.1"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.2"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "af523e59de94de05b9b367a2ca4d63233aacd222"
registries = "General"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.12.5"
weakdeps = ["StyledStrings"]

    [deps.ColorTypes.extensions]
    StyledStringsExt = "StyledStrings"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.5.5+2"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.7.0"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"
version = "1.11.0"

[[deps.FixedPointNumbers]]
deps = ["Random", "Statistics"]
git-tree-sha1 = "59af96b98217c6ef4ae0dfe065ac7c20831d1a84"
registries = "General"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.6"

[[deps.Hyperscript]]
deps = ["Test"]
git-tree-sha1 = "179267cfa5e712760cd43dcae385d7ea90cc25a4"
registries = "General"
uuid = "47d2ed2b-36de-50cf-bf87-49c2cf4b8b91"
version = "0.0.5"

[[deps.HypertextLiteral]]
deps = ["Tricks"]
git-tree-sha1 = "d1a86724f81bcd184a38fd284ce183ec067d71a0"
registries = "General"
uuid = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
version = "1.0.0"

[[deps.IOCapture]]
deps = ["Logging", "Random"]
git-tree-sha1 = "0ee181ec08df7d7c911901ea38baf16f755114dc"
registries = "General"
uuid = "b5f81e59-6552-4d32-b1f0-c071b021bf89"
version = "1.0.0"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.JuliaSyntaxHighlighting]]
deps = ["StyledStrings"]
uuid = "ac6e5ff7-fb65-4e79-a425-ec3bc9c03011"
version = "1.12.0"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "1.0.0"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "LibSSH2_jll", "Libdl", "OpenSSL_jll", "Zlib_jll", "Zstd_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.22.0+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl", "OpenSSL_jll", "Zlib_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.104+0"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.13.0"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.MIMEs]]
git-tree-sha1 = "c64d943587f7187e751162b3b84445bbbd79f691"
registries = "General"
uuid = "6c6e2e6c-3030-632d-7369-2d6c69616d65"
version = "1.1.0"

[[deps.Markdown]]
deps = ["Base64", "JuliaSyntaxHighlighting", "StyledStrings"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2026.11.5"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.3.0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.30+1"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "3.5.8+0"

[[deps.PlutoUI]]
deps = ["AbstractPlutoDingetjes", "Base64", "ColorTypes", "Dates", "Downloads", "FixedPointNumbers", "Hyperscript", "HypertextLiteral", "IOCapture", "InteractiveUtils", "Logging", "MIMEs", "Markdown", "Random", "Reexport", "URIs", "UUIDs"]
git-tree-sha1 = "9869376035f47756b8b8e711fd0d06a06d51da6f"
registries = "General"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.84"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
registries = "General"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "1.0.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.Statistics]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "e2b53ce13a53367e96601081e33d34746b571bad"
registries = "General"
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.11.5"

    [deps.Statistics.extensions]
    SparseArraysExt = ["SparseArrays"]

    [deps.Statistics.weakdeps]
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"

[[deps.StyledStrings]]
uuid = "f489334b-da3d-4c2e-b8f0-e476e12c162b"
version = "1.11.0"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.Tricks]]
git-tree-sha1 = "311349fd1c93a31f783f977a71e8b062a57d4101"
registries = "General"
uuid = "410a4b4d-49e4-4fbc-ab6d-cb71b17b3775"
version = "0.1.13"

[[deps.URIs]]
deps = ["Serialization"]
git-tree-sha1 = "eb3b85ca904a1d1647b15acc091b113b8874b648"
registries = "General"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.7.3"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.3.2+0"

[[deps.Zstd_jll]]
deps = ["CompilerSupportLibraries_jll", "Libdl"]
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.7+1"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.15.0+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.70.0+0"

[registries.General]
url = "https://github.com/JuliaRegistries/General.git"
uuid = "23338594-aafe-5451-b93e-139f81909106"
"""

# ╔═╡ Cell order:
# ╟─ab240769-b91c-54a2-8dba-7994a0cfea86
# ╟─673da6c8-85d3-5826-bc69-c215e4d115ed
# ╟─f2e0b72f-a861-5b9e-a7fe-a822be413410
# ╟─37b6277b-c8cd-58fa-97a2-579b7e741a83
# ╟─f8ec021c-91e8-5028-b07b-3bfce7a9c7b8
# ╟─c57361e0-0e65-5d35-a3f6-52b3bdbcec58
# ╟─9b624ac1-38eb-5f75-92fb-cf1a20ad7431
# ╟─7d4b5c14-c466-5e86-8d98-eead47bb25ec
# ╟─25570e77-bab5-510f-ace1-c4a629a9a0a9
# ╟─e57baa5f-d2dd-5703-8d63-930b36800642
# ╟─d31ae382-e679-5f89-9aa6-79d63b61e731
# ╟─536a8cba-c25f-52de-bc69-d62397a7495a
# ╟─e14c116b-569b-5e95-9340-d061d6c860f9
# ╟─3bcf4af3-0dc6-5bfe-8fc2-5c843fef15bb
# ╟─2905a07e-7275-5a1f-8da1-173d2115291b
# ╟─b9f062c4-3a8a-50fd-ad65-66dd7f2ba562
# ╟─66edec9b-4883-549d-91f2-f95842ad6a30
# ╟─11b7c89e-11f5-597e-8ac3-d4fb28f4fcdc
# ╟─1a0848f4-a9a4-57ef-b484-9cf90815e5b3
# ╟─bf808ad8-af44-56f9-823a-d0b9aa45f140
# ╟─5ffda40c-ae49-53a5-adb7-d682d665e95a
# ╟─4a3794c9-d90e-55a3-a3c1-a2e86228cae3
# ╠═9147dcdf-525b-5375-9677-c74bf7eddef1
# ╟─8b406888-7fb7-5199-9d84-04abccdc4dc6
# ╟─782fcf69-d9cc-56f1-a6f1-0d5ee8d19de8
# ╟─0952a6d9-f669-5a92-ac3f-0b256e5de6d6
# ╟─621ad256-0d2a-5876-bdfb-87be83b3fefd
# ╟─af5383d7-8433-5e05-9f13-1fa2bb8eafcd
# ╠═8b2319fa-8d2d-5c68-ad8e-b06d79db9c6f
# ╟─56be122b-e948-5c8f-bd51-9502618d44e5
# ╟─ab8df137-3b7b-508f-a710-c129ab4165a3
# ╟─dfb6acb1-693b-504c-9da6-2e92762975da
# ╟─c1745c6f-3a83-5c94-95e8-a084ecea5c18
# ╟─75c9b638-b1f9-549e-9e98-24b177ff6cc9
# ╟─6a6b11f5-bac6-5bdf-add0-c850db35355e
# ╟─edef0bb8-5036-5343-aacb-7033092323d1
# ╟─2b466f0d-a580-5d71-9076-015836e9c5d3
# ╟─254ecb47-7b1c-5f74-a754-580d2a8d206e
# ╟─5322477c-da57-589d-8440-b8d1836fb966
# ╟─eacce52f-028d-5377-862b-5e2b5331e339
# ╟─4bec4e4f-bcea-511a-83fc-dc61e68d0fce
# ╟─1b9e919f-82c1-5f8f-887a-c88f967f1928
# ╟─2c44e52c-1084-5cbd-bb01-dbc0f8fbd554
# ╟─3b3d20f1-d1a4-5ce4-b646-ef7631703248
# ╟─779eed1b-ea94-5944-a687-ebf0b793b7a8
# ╟─7fb98793-e127-54ae-9c11-bc473f74140d
# ╟─5e6d04c7-a5bc-55f3-babe-3f6f21283216
# ╟─6b12012f-a0cc-5ff9-ace2-5e622036d05c
# ╟─36738b32-0866-53bc-ad52-35c3667ef17d
# ╟─18a128da-b9f4-5e1d-b61e-63b7976a1efa
# ╟─fe5c995a-e4c9-5195-a92d-41fec3c706c6
# ╟─3d6ecd14-e5c3-53c7-a0d5-28733c9f9df9
# ╟─7f79b4f4-0149-5c23-a509-792fc88d96a5
# ╟─0ac0aa6f-97ce-5908-b38c-afcb00fc63c9
# ╟─b49e969e-c5f7-530a-bab8-2f36ce395bd8
# ╟─cb2b3958-cf5d-51cf-aabf-c73775dbf08d
# ╟─9bb26475-95c0-5488-9c8b-34466f0a041f
# ╟─4847e9c5-e788-5b69-b965-eff0395f5f96
# ╟─e4dddcd0-fbf8-58c6-9ffa-c642b7b38589
# ╟─8b371d0f-c011-58e3-bbab-741346b96d76
# ╟─a2251216-009d-5424-b3ec-3169ebecff66
# ╟─db8d54f8-1522-56cd-91a5-d0f988fc18d7
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
