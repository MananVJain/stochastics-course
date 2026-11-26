### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 9adc270d-81df-5998-8945-ee6da095792f
# Packages
begin
	using PlutoUI, Random, Statistics, Markdown
end

# ╔═╡ eab1c160-5d31-531f-b8f8-8d5a63e7f229
md"""
# Tutorial 04: Monte Carlo Methods
*Stochastic Modeling and Simulation*\
Date: 19.11.2026
"""

# ╔═╡ 1bee27fd-ffd8-5bfe-810b-027053673c2a
TableOfContents(title = "Contents", aside = true, depth = 2)

# ╔═╡ 8746bf88-86e6-59ab-b2d8-2b37cc31e2d1
md"""
!!! info "Refresher"
    - The expectation of a function ``g`` of a random variable ``X`` with density ``p`` is the integral ``E[g(X)] = \int g(x)\,p(x)\,dx``.
    - The uniform distribution on an interval ``(a, b)`` has the density ``1/(b - a)``.
    - For independent random variables ``X`` and ``Y`` and a constant ``c``: ``\mathrm{Var}[X + Y] = \mathrm{Var}[X] + \mathrm{Var}[Y]`` and ``\mathrm{Var}[cX] = c^2\,\mathrm{Var}[X]``.

Colours in formulas and figures: ``\textcolor{#EE7733}{\text{orange}}`` for quantities computed from random samples, which is different every time you run; ``\textcolor{#4477AA}{\text{blue}}`` for exact quantities; ``\textcolor{#228833}{\text{green}}`` for the size of the domain; ``\textcolor{#AA3377}{\text{purple}}`` for the average of sampled function values.
"""

# ╔═╡ 914e8d27-fdbd-55dd-8c6c-691e0c7c374f
md"""
## 1. Monte Carlo methods

A Monte Carlo method computes a deterministic quantity from random numbers. It is used in:

1. **Integration:** areas, volumes, expectations, and integrals in many dimensions (this tutorial);
2. **Sampling:** generating samples from a prescribed probability distribution (Chapter 6);
3. **Optimisation:** finding the minimum of a function (Chapter 7).

The methods were developed at Los Alamos in the 1940s by S. Ulam, J. von Neumann and N. Metropolis. All the above tasks depend on this principle: the average of many independent random samples approaches an expectation. This tutorial develops towards that, the Monte Carlo estimator ``\theta_N``.
"""

# ╔═╡ 147c75b8-e586-5bbf-a052-b2f8e1353a4d
md"""
### 2.1 The fraction of points inside is a sample mean

Assign to the ``i``-th point the number ``X_i = 1`` if it lies in ``S`` and ``X_i = 0`` otherwise. The sum ``X_1 + \dots + X_N`` counts the points inside, so the fraction of points inside is the sample mean of the ``X_i``:

**(2) Sample mean**
```math
\textcolor{#EE7733}{\bar X_N} = \frac{1}{N} \sum_{i=1}^{N} X_i = \textcolor{#EE7733}{\frac{N_{\text{inside}}}{N}} .
```

For example, five points of which the first, third and fourth lie inside give ``X_1, \dots, X_5 = 1, 0, 1, 1, 0`` and ``\bar X_5 = 3/5``. Below Figure 2.1, the indicators of the most recent points are listed.

Each point lies in ``S`` with probability ``p = F/V``, so ``E[X_i] = p``. Then ``E[V \bar X_N] = Vp = F``.

!!! info "The estimate is an average"
    ```math
    \textcolor{#EE7733}{\theta_N} = \textcolor{#228833}{V}\,\textcolor{#EE7733}{\bar X_N} = \frac{1}{N} \sum_{i=1}^{N} \textcolor{#228833}{V} X_i .
    ```
    Each point contributes the value ``V`` if it lies inside and 0 if it lies outside, and the estimate ``\theta_N`` is the average of these ``N`` random contributions. On average it equals the true value ``F``. Every Monte Carlo estimator has this form: **an average of ``N`` independent random values whose expectation is the quantity sought.**

The following questions arise. Does the estimate get closer to ``F`` as ``N`` grows (Section 3)? How does the method work for integrals of functions (Section 4)? How large is the error (Section 5)?
"""

# ╔═╡ 9fdced0c-3edf-51bc-a84b-a69665229e68
md"""
## 3. The law of large numbers

The estimate in Figure 2.1 fluctuates for small ``n`` and settles as ``n`` grows. This behaviour is described by the law of large numbers.

!!! theorem "Law of large numbers"
    Let ``X_1, X_2, \dots`` be independent random variables with the same distribution and finite mean ``\mu``. Then the sample mean ``\bar X_N`` converges to ``\mu`` as ``N \to \infty``, in the following two senses.

    **(3) Weak law.** For every ``\varepsilon > 0``,
    ```math
    \lim_{N \to \infty} P\big(\,|\textcolor{#EE7733}{\bar X_N} - \textcolor{#4477AA}{\mu}| > \varepsilon\,\big) = 0 .
    ```
    **(4) Strong law.**
    ```math
    P\Big(\lim_{N \to \infty} \textcolor{#EE7733}{\bar X_N} = \textcolor{#4477AA}{\mu}\Big) = 1 .
    ```

That is, the sample mean converges to the expected value as the number of observations grows.

For the indicators of Section 2.1, ``\mu = F/V``; hence ``V \bar X_N \to F``, and the estimate (1) converges to the size of the region.

**The weak law** makes a statement about each ``N`` separately. For a fixed ``\varepsilon``, the probability that the estimate computed from ``N`` points deviates from ``\mu`` by more than ``\varepsilon`` tends to zero as ``N`` increases. If the computation with ``N`` points is repeated independently many times, the fraction of repetitions with an error larger than ``\varepsilon`` is close to this probability, and is therefore small for large ``N``.

**The strong law** makes a statement about the entire sequence ``\bar X_1, \bar X_2, \dots`` of a single run in which points are added one at a time. With probability one, this sequence converges to ``\mu``. Equivalently, for every ``\varepsilon > 0`` there exists, with probability one, an index ``N_0`` such that ``|\bar X_N - \mu| \le \varepsilon`` for all ``N \ge N_0``. The index ``N_0`` depends on the run and is not known in advance.

The strong law implies the weak law. In general the converse fails, but for independent, identically distributed variables with finite mean both laws hold.
"""

# ╔═╡ 54a82fec-9a61-50e2-9134-c15aa6d26ac7
md"""
## 4. The Monte Carlo estimator for integrals

Most quantities of interest in science are integrals of functions rather than areas of regions. An example from physics is

```math
\int_0^\infty \frac{x^3}{e^x - 1}\,dx = \frac{\pi^4}{15} = 6.4939 .
```

By Planck's law of black-body radiation, the total power radiated by a black body is proportional to this integral, and its value yields the Stefan–Boltzmann law. The integrand has no elementary antiderivative, so the integral cannot be computed with the fundamental theorem of calculus. In this case the value is nevertheless known, because expanding ``1/(e^x - 1)`` as a geometric series and integrating term by term gives ``6\zeta(4) = \pi^4/15``, and is used here just as an example. For most integrands no such closed form exists, and numerical methods like Monte Carlo are required.

**In this example**, we consider only the integral over the finite interval ``[a, b] = [0, 15]``:

```math
\textcolor{#4477AA}{F} = \int_0^{15} f(x)\,dx, \qquad f(x) = \frac{x^3}{e^x - 1} .
```

The remaining part, ``x > 15``, contributes only 0.0013, which is 0.02 % of the total and smaller than the accuracy of the estimates in this section.


### Method 1: points in a box

The integral ``F`` is the area of the region between the graph of ``f`` and the ``x``-axis. Rule (1) measures areas, so it applies directly. We enclose the region in the box ``[0, 15] \times [0, 1.5]``, whose area is ``\textcolor{#228833}{V} = 15 \times 1.5 = 22.5``. Each sample requires **two** random numbers: a horizontal position ``x_i``, uniform on ``[0, 15]``, and a height ``y_i``, uniform on ``[0, 1.5]``. The sample counts if the point lies below the curve, that is, if ``y_i \le f(x_i)``:

**(5) Method 1**
```math
\textcolor{#4477AA}{F} \;\approx\; \textcolor{#228833}{V} \cdot \frac{1}{N} \sum_{i=1}^{N} \textcolor{#EE7733}{\mathbf{1}\{y_i \le f(x_i)\}} .
```

This method has two weaknesses. First, each sample contributes only the value 1 or 0, so the estimate records whether a point was a hit and nothing more. Second, the result depends on the random height ``y_i``, which adds randomness without adding information about ``f``.

### Method 2: heights instead of hits

Fix a position ``x_i`` and consider the random height ``y_i``. Since ``y_i`` is uniform on ``[0, 1.5]``, the point lies below the curve with probability

```math
P\big(y_i \le f(x_i)\big) = \frac{f(x_i)}{1.5} .
```

This probability can be computed exactly, so there is no need to draw ``y_i`` at all. We replace the random outcome 1 or 0 by its probability. The contribution ``\textcolor{#228833}{V} \cdot \mathbf{1}\{y_i \le f(x_i)\}`` of a sample then becomes

```math
\textcolor{#228833}{V} \cdot \frac{f(x_i)}{1.5} = \textcolor{#228833}{(b - a)} \cdot 1.5 \cdot \frac{f(x_i)}{1.5} = \textcolor{#228833}{(b - a)}\, f(x_i) .
```

Each sample now needs only **one** random number, ``x_i``, and contributes the area of a rectangle: the width ``b - a`` of the interval times the height ``f(x_i)`` of the curve at that point. The estimate is the average of these areas:

**(6) Method 2**
```math
\textcolor{#4477AA}{F} \;\approx\; \frac{1}{N} \sum_{i=1}^{N} \textcolor{#228833}{(b - a)}\, f(x_i) = \textcolor{#228833}{(b - a)}\;\textcolor{#AA3377}{\langle f \rangle}, \qquad x_i \text{ uniform on } (a, b).
```

Here ``\textcolor{#AA3377}{\langle f \rangle}`` is the average height of the curve at the samples. On average, the estimate is the same as in Method 1, but the randomness of ``y_i`` is gone, so it scatters less. In the language of probability, (6) estimates ``\textcolor{#228833}{(b - a)}\,E[f(X)]`` for ``X`` uniform on ``(a, b)``.

Method 2 still has one weakness. The samples are spread evenly over ``[0, 15]``, although ``f`` is close to zero for ``x > 10``. A third of the samples therefore contribute almost nothing, while the region near the peak at ``x \approx 3``, which determines most of the integral, receives no more samples than anywhere else.

### Method 3: samples from another density

To place more samples where ``f`` is large, the samples must be drawn from a non-uniform density ``q``. The estimate must then be corrected: a region that is sampled twice as often would otherwise be counted twice as much.

The correction is already present in Method 2. There, every sample is multiplied by ``b - a``, which is the reciprocal of the uniform density ``q(x) = 1/(b - a)``. Each sample therefore contributes its function value divided by the density from which it was drawn:

```math
\textcolor{#228833}{(b - a)}\, f(x_i) = \frac{f(x_i)}{q(x_i)} .
```

Written in this form, the rule holds for **any** density ``q``. Where ``q`` is large, many samples are drawn, and dividing by ``q`` makes each of them count less; where ``q`` is small, few samples are drawn, and each counts more. In formulas,

**(7) An integral as an expectation**
```math
\textcolor{#4477AA}{F} = \int f(x)\,dx = \int \frac{f(x)}{q(x)}\;q(x)\,dx = E_q\!\left[\frac{f(X)}{q(X)}\right], \qquad X \sim q ,
```

provided that ``q(x) > 0`` wherever ``f(x) \neq 0``. Section 4.1 uses this freedom to choose ``q``.
"""

# ╔═╡ 71bde1e6-ebff-5ecc-ba5a-09c8d6fb32bf
md"""
### 4.1 Choosing the density: importance sampling

Uniform samples on ``[0, 15]`` treat the whole interval alike, although ``f`` is close to zero beyond ``x \approx 10``. Formula (7) allows any density ``q``. Choosing ``q`` so that more samples fall where ``|f|`` is large is called **importance sampling**.

Method 3 of Figure 4.1 offers four densities. Work through the following tasks with the figure before reading on. Play each case several times, because a single run can mislead.
"""

# ╔═╡ 52c979d4-d598-51f1-b675-8786ae02976a
md"""
## 5. The accuracy of the estimator

The exact value ``F`` is a fixed number; the estimate ``\theta_N`` is computed from random samples and is therefore a random variable. Two computations with different random numbers give different results. Figure 5.1 repeats the computation of Figure 2.1 many times.
"""

# ╔═╡ d86a8f78-250b-599e-b969-23fdbf0a376b
md"""
### 5.2 How the density ``q`` changes the variance

By (9), the choice of ``q`` affects the variance only through the ratio ``f/q``. Figure 5.3 repeats the computation of ``\theta_N`` many times, with and without a density ``q``, and collects the results in histograms. The left panel shows what is computed: the area under ``f`` is the integral, and the dashed curves are the densities from which the samples are drawn. Two integrals are available: the integral of Section 4, and ``\int_0^1 x^3\,dx``, for which the variances can also be computed by hand.
"""

# ╔═╡ 4e2e5546-c695-4710-86f5-da73737d2e75
md"""
### 6.2 Why random points instead of a grid

A familiar way to compute an integral is to evaluate ``f`` at evenly spaced points, a grid, and to average the values. In one dimension a grid is very accurate: a handful of points suffices.

In ``d`` dimensions the grid needs points along every axis, and it must combine every value on one axis with every value on all other axes. With ``n`` points per axis the grid has ``n^d`` points:

- 10 points per axis in 2 dimensions: ``10^2 = 100`` points;
- 10 points per axis in 6 dimensions: ``10^6`` points, one million;
- 10 points per axis in 20 dimensions: ``10^{20}`` points, about 3000 years of computing at ``10^9`` evaluations per second.

Random points do not have this problem. Their error ``\sigma_f/\sqrt{N}`` depends on the number of points ``N``, not on the number of axes.

Figure 6.2 makes this concrete. For the integral of ``e^{-|x|^2}`` over the cube ``[0, 1]^d``, it shows how many evaluations each method needs to reach an accuracy of 1 %. For ``d \le 5`` the grid needs fewer; from ``d = 6`` on, random points need fewer, and the gap grows with every additional dimension.
"""

# ╔═╡ 3f3b70c6-53aa-522f-8a26-93f25114764a
md"""
## 7. Outlook (what we will see in next classes based on this tutorial)

The following chapters build on this tutorial: the estimator ``\theta_N`` with its standard deviation ``\sigma_f/\sqrt{N}``, and the assumption of independent samples.

- **Variance reduction (Chapter 5).** Importance sampling reduces the error without increasing ``N``. Antithetic variates and Rao–Blackwellization are further methods.
- **Sampling (Chapter 6).** Importance sampling requires a density ``q`` that resembles ``f`` and can be sampled directly. In many dimensions such a density is rarely available (Section 6), and the normalising constant of the target distribution is often unknown. Markov chain Monte Carlo constructs a Markov chain whose stationary distribution (Tutorial 03) is the target distribution, and uses its states as samples in ``\theta_N``. These samples are dependent, so the variance (9) must be revised.
- **Optimisation (Chapter 7).** Stochastic search, simulated annealing and evolution strategies use random points to search for the minimum of a function.
- **Stochastic processes (Chapters 8 to 11).** Expectations over simulated paths of random walks, stochastic differential equations and reaction networks are again computed with ``\theta_N``.
"""

# ╔═╡ 116996ea-7c8e-5119-b707-775db4c783a3
md"""
## Summary

!!! info "Equations of this tutorial"
    ``\textcolor{#EE7733}{\text{Orange}}``: from random samples. ``\textcolor{#4477AA}{\text{Blue}}``: exact. ``\textcolor{#228833}{\text{Green}}``: size of the domain. ``\textcolor{#AA3377}{\text{Purple}}``: average of sampled function values.

    **(1) Size of a region** ``\quad \textcolor{#4477AA}{F} \approx \textcolor{#228833}{V}\,\textcolor{#EE7733}{N_{\text{inside}}/N}``

    **(2) Sample mean** ``\quad \textcolor{#EE7733}{\bar X_N} = \frac{1}{N}\sum_{i=1}^N X_i``

    **(3) Weak law** ``\quad \lim_{N\to\infty} P(|\textcolor{#EE7733}{\bar X_N} - \textcolor{#4477AA}{\mu}| > \varepsilon) = 0``

    **(4) Strong law** ``\quad P(\lim_{N\to\infty} \textcolor{#EE7733}{\bar X_N} = \textcolor{#4477AA}{\mu}) = 1``

    **(7) An integral as an expectation** ``\quad \textcolor{#4477AA}{F} = E_q[f(X)/q(X)]``, ``X \sim q``

    **(8) Monte Carlo estimator** ``\quad \textcolor{#EE7733}{\theta_N} = \frac{1}{N}\sum_{i=1}^N \frac{f(x_i)}{q(x_i)}``, ``x_i \sim q``

    **(9) Variance** ``\quad \mathrm{Var}[\textcolor{#EE7733}{\theta_N}] = \frac{1}{N}\,\mathrm{Var}_q[f(X)/q(X)]``; standard deviation ``\sigma_f/\sqrt{N}``

!!! warning "Sources of error"
    - **Random error:** decreases as ``1/\sqrt{N}``, by (9).
    - **Systematic error:** does not decrease with ``N``, and the scatter of the estimates does not reveal it. Example: a density ``q`` that is zero where ``f`` is not (Task 4.4).
    - **Dependent samples:** the law of large numbers and formula (9) assume independent samples.
    - **Rare contributions:** if the values ``f/q`` are mostly zero and rarely large, the estimate needs very many samples (Tasks 4.5 and 6.2).

## Practice questions
"""

# ╔═╡ 8dc259a1-a819-52f7-9997-9f1d47fe96a6
md"""
## Programming exercises

**Exercise 1. Volume from random points.** Complete `volume(inside, d, N, rng)`. The function `inside(p)` returns `true` if the point `p`, a vector of length `d`, lies in the region; the region lies in the cube ``[-1.5, 1.5]^d``. Return the estimate (1).
"""

# ╔═╡ 140f638d-831d-535b-9ac9-4147a41e63f1
function volume(inside, d, N, rng)
	return missing   # your code here
end

# ╔═╡ e0a2f327-1114-5459-91fa-2f90fe05e11a
md"""
**Exercise 2. Monte Carlo integration.** Complete `mc_integrate(f, a, b, N, rng)` so that it returns the estimate (6) of ``\int_a^b f(x)\,dx`` from ``N`` uniform samples.
"""

# ╔═╡ 299462b7-fb44-58b4-a4a8-9497d34873b5
function mc_integrate(f, a, b, N, rng)
	return missing   # your code here
end

# ╔═╡ a837caa2-be3f-5e67-ab27-499d948c9821
md"""
**Exercise 3. Correcting an importance sampler.** `is_planck(N, rng)` should estimate ``F = \int_0^{15} x^3/(e^x - 1)\,dx`` with the density ``q(x) = x^3 e^{-x}/6`` of Task 4.3. The function contains one error. Predict whether its result is too large or too small, then correct it. The integrand is `f_planck(x)`, the density `q_gamma(x)`.
"""

# ╔═╡ 0eaab4a4-855b-5f79-b32b-bbef374983ea
md"""
## Further reading

- A. B. Owen, *Monte Carlo theory, methods and examples*, 2013, Chapters 1, 2 and 9: <https://artowen.su.domains/mc/>.
- C. P. Robert and G. Casella, *Monte Carlo Statistical Methods*, 2nd ed., Springer, 2004, Chapter 3.
- N. Metropolis and S. Ulam, "The Monte Carlo method", *Journal of the American Statistical Association* 44 (1949) 335–341.

## References

- I. F. Sbalzarini and C. Zechner, *Stochastic Modeling and Simulation*, lecture notes, TU Dresden, Chapter 4.
"""

# ╔═╡ 6603569a-7c85-5efe-884e-947b9f7f085c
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
.pluto-docs-binding{display:none}
</style>"""

# ╔═╡ 4aa99482-2be3-5b43-b679-abd68b95a4ec
# Figures: a small SVG plotting library for Figures 5.2 and 6.2
begin
	const COL = (blue = "#4477AA", orange = "#EE7733", red = "#CC3311", green = "#228833", grey = "#999999", ink = "#222222")

	# short number format: d significant digits, scientific notation for very small or large values
	function fmt(x::Real; d = 3)
		x isa Integer && return string(x)
		isfinite(x) || return x > 0 ? "∞" : "−∞"
		x == 0 && return "0"
		e = floor(Int, log10(abs(x)))
		(e < -3 || e >= 6) && return string(round(x / 10.0^e, sigdigits = d)) * " × 10" * sup(e)
		s = string(round(x, sigdigits = d)); endswith(s, ".0") ? s[1:end-2] : s
	end
	sup(e) = map(c -> Dict(zip("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))[c], string(e))
	xesc(s) = replace(string(s), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")

	# a figure collects SVG elements in data coordinates; `over` holds elements drawn on top of the axes
	mutable struct Fig
		w::Int; h::Int; l::Int; r::Int; t::Int; b::Int
		xr::NTuple{2, Float64}; yr::NTuple{2, Float64}; xlog::Bool; ylog::Bool
		xlabel::String; ylabel::String; xticks::Any; yticks::Any; ytl::Any
		body::IOBuffer; over::IOBuffer; id::String
	end
	fig(; w, h, xr, yr, xlabel = "", ylabel = "", xlog = false, ylog = false, xticks = nothing, yticks = nothing, yticklabels = nothing, l = 62, r = 16, t = 14, b = 46) =
		Fig(w, h, l, r, t, b, Float64.(xr), Float64.(yr), xlog, ylog, xlabel, ylabel, xticks, yticks, yticklabels, IOBuffer(), IOBuffer(), string(rand(UInt32), base = 36))

	# data → pixel coordinates
	_s(v, lg) = lg ? log10(max(v, 1e-300)) : v
	X(f, x) = ((a, b) = _s.(f.xr, f.xlog); f.l + (_s(x, f.xlog) - a) / (b - a) * (f.w - f.l - f.r))
	Y(f, y) = ((a, b) = _s.(f.yr, f.ylog); f.h - f.b - (_s(y, f.ylog) - a) / (b - a) * (f.h - f.t - f.b))
	_n(v) = string(round(v; digits = 1))
	_dash(d) = d === nothing ? "" : " stroke-dasharray=\"$(d)\""
	raw!(f, s; over = false) = (print(over ? f.over : f.body, s); f)

	line!(f, x, y; c, w = 1.8) = raw!(f, "<path d=\"" * join((i == 1 ? "M" : "L") * _n(X(f, x[i])) * "," * _n(Y(f, y[i])) for i in eachindex(x)) * "\" fill=\"none\" stroke=\"$(c)\" stroke-width=\"$(w)\" stroke-linejoin=\"round\"/>")
	dots!(f, x, y; c, r = 3.2) = (foreach(i -> raw!(f, "<circle cx=\"$(_n(X(f, x[i])))\" cy=\"$(_n(Y(f, y[i])))\" r=\"$(r)\" fill=\"$(c)\" opacity=\"0.9\"/>"), eachindex(x)); f)
	seg!(f, x0, y0, x1, y1; c = COL.grey, w = 1.2, dash = nothing) =
		raw!(f, "<line x1=\"$(_n(X(f, x0)))\" y1=\"$(_n(Y(f, y0)))\" x2=\"$(_n(X(f, x1)))\" y2=\"$(_n(Y(f, y1)))\" stroke=\"$(c)\" stroke-width=\"$(w)\"$(_dash(dash))/>")
	text!(f, x, y, str; c = COL.ink, size = 12, anchor = "start", dy = 0, bg = false) =
		raw!(f, "<text x=\"$(_n(X(f, x)))\" y=\"$(_n(Y(f, y) + dy))\" font-size=\"$(size)\" fill=\"$(c)\" text-anchor=\"$(anchor)\" dominant-baseline=\"middle\"" *
			(bg ? " paint-order=\"stroke\" stroke=\"white\" stroke-width=\"3.5\"" : "") * ">$(xesc(str))</text>"; over = true)

	# legend: items are (label, colour) for a line or (label, colour, :dot) for a dot
	function legend!(f, items; at = :tr)
		n = length(items); wd = maximum(length(first(it)) for it in items) * 6.6 + 34
		x0 = at == :tr ? f.w - f.r - wd - 4 : f.l + 10; y0 = f.t + 8
		raw!(f, "<rect x=\"$(_n(x0 - 6))\" y=\"$(_n(y0 - 4))\" width=\"$(_n(wd + 8))\" height=\"$(18n + 4)\" fill=\"white\" opacity=\"0.85\"/>"; over = true)
		for (i, it) in enumerate(items)
			y = y0 + 18(i - 0.5)
			raw!(f, (length(it) == 3 ? "<circle cx=\"$(_n(x0 + 10))\" cy=\"$(_n(y))\" r=\"3.5\" fill=\"$(it[2])\"/>" :
				"<line x1=\"$(_n(x0))\" x2=\"$(_n(x0 + 20))\" y1=\"$(_n(y))\" y2=\"$(_n(y))\" stroke=\"$(it[2])\" stroke-width=\"2.2\"/>") *
				"<text x=\"$(_n(x0 + 28))\" y=\"$(_n(y))\" font-size=\"12\" dominant-baseline=\"middle\">$(xesc(it[1]))</text>"; over = true)
		end
		f
	end

	logticks(r) = [10.0^k for k in ceil(Int, log10(r[1])):floor(Int, log10(r[2]))]
	ticklabel(t, lg) = lg ? "10" * sup(round(Int, log10(t))) : isinteger(t) ? string(Int(t)) : string(t)
	function svgstring(f::Fig)
		io = IOBuffer(); x0, x1, y0, y1 = f.l, f.w - f.r, f.t, f.h - f.b
		print(io, "<svg class=\"fig\" xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 $(f.w) $(f.h)\" width=\"$(round(Int, 0.97f.w))\" font-family=\"system-ui,sans-serif\">",
			"<clipPath id=\"c$(f.id)\"><rect x=\"$(x0)\" y=\"$(y0 - 2)\" width=\"$(x1 - x0 + 2)\" height=\"$(y1 - y0 + 4)\"/></clipPath>",
			"<g clip-path=\"url(#c$(f.id))\">", String(f.body.data[1:f.body.size]), "</g>", "<path d=\"M$(x0),$(y0)V$(y1)H$(x1)\" fill=\"none\" stroke=\"#333\" stroke-width=\"0.9\"/>")
		xt = something(f.xticks, logticks(f.xr)); yt = something(f.yticks, logticks(f.yr))
		for t in xt
			x = X(f, t)
			print(io, "<line x1=\"$(_n(x))\" x2=\"$(_n(x))\" y1=\"$(y1)\" y2=\"$(y1 + 4)\" stroke=\"#333\"/><text x=\"$(_n(x))\" y=\"$(y1 + 16)\" font-size=\"11.5\" fill=\"#555\" text-anchor=\"middle\">$(ticklabel(t, f.xlog))</text>")
		end
		for (t, s) in zip(yt, something(f.ytl, ticklabel.(yt, f.ylog)))
			y = Y(f, t)
			print(io, "<line x1=\"$(x0 - 4)\" x2=\"$(x0)\" y1=\"$(_n(y))\" y2=\"$(_n(y))\" stroke=\"#333\"/><text x=\"$(x0 - 7)\" y=\"$(_n(y + 4))\" font-size=\"11.5\" fill=\"#555\" text-anchor=\"end\">$(s)</text>")
		end
		print(io, "<text x=\"$(_n((x0 + x1) / 2))\" y=\"$(f.h - 8)\" font-size=\"13\" text-anchor=\"middle\">$(xesc(f.xlabel))</text>",
			"<text transform=\"translate(14,$(_n((y0 + y1) / 2))) rotate(-90)\" font-size=\"13\" text-anchor=\"middle\">$(xesc(f.ylabel))</text>", String(f.over.data[1:f.over.size]), "</svg>")
		String(take!(io))
	end

	# a figure with its caption
	struct Panel
		fig::Fig; caption::Any
	end
	figure(f; caption) = Panel(f, caption)
	tohtml(x) = sprint(show, MIME"text/html"(), x)
	Base.show(io::IO, ::MIME"text/html", p::Panel) = print(io, "<div class=\"fg\">", svgstring(p.fig), "<div class=\"fg-cap\">", tohtml(p.caption), "</div></div>")
end;

# ╔═╡ 2d77a988-f115-5b4f-8439-5ac272cd6ae7
# Interaction: seed button, pseudocode, and animated figures drawn in the browser
begin
	Seed(default = 0; label = "New random numbers") = CounterButton(label)

	# a Julia value as a JavaScript literal, for the options of an animated figure
	js(x::Integer) = string(x)
	js(x::AbstractString) = repr(x)

	# Pseudocode with numbered lines
	function pseudo(lines; title = "")
		HTML("<div class=\"pc\">" * (title == "" ? "" : "<div class=\"pc-head\">$(xesc(title))</div>") *
			join("<div class=\"pc-ln\"><span class=\"pc-no\">$(i)</span><code>$(xesc(l))</code></div>" for (i, l) in enumerate(lines)) * "</div>")
	end

	# An animated figure: the drawing code (MCJS, below) runs in the browser, so that every run uses new random numbers
	struct Widget
		kind::String; opts::String; caption::Any
	end
	widget(kind; caption, opts...) = Widget(kind, "{" * join(["\"$(k)\":$(js(v))" for (k, v) in opts], ",") * "}", caption)
	function Base.show(io::IO, ::MIME"text/html", w::Widget)
		print(io, """<div class="mcw"><div class="mc-in"></div><div class="fg-cap">$(tohtml(w.caption))</div>
		<script>
		const root = currentScript.parentElement.querySelector(".mc-in");
		for (let i = 0; !window.MC && i < 200; i++) await new Promise(r => setTimeout(r, 50));
		window.MC.$(w.kind)(root, $(w.opts), invalidation);
		</script></div>""")
	end
	mc_library() = HTML("<script>" * MCJS * "</script>")
	const MCJS = raw"""
window.MC = (() => {
'use strict';
const C = { blue: '#4477AA', orange: '#EE7733', red: '#CC3311', green: '#228833', purple: '#AA3377', pale: '#f6d3b5', ink: '#222', sky: '#d6e2f0', band: 'rgba(68,119,170,0.13)' };
const FONT = 'system-ui,-apple-system,"Segoe UI",Roboto,sans-serif';
const sup = e => String(e).replace(/./g, c => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.indexOf(c)]);
const sep = n => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
function fmt(x, d = 4) {
	if (!isFinite(x)) return '–';
	if (x === 0) return '0';
	const e = Math.floor(Math.log10(Math.abs(x)));
	return e < -3 || e > 5 ? (x / 10 ** e).toFixed(Math.max(d - 2, 1)) + ' × 10' + sup(e) : String(+x.toPrecision(d));
}
const cache = {};
const U = Math.random, expo = () => -Math.log(1 - U());
function gauss() { let u = 0; while (u === 0) u = U(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * U()); }
const span = (col, s) => `<span style="color:${col}">${s}</span>`;
// record the running estimate at about 300 values of n
const record = (n, N) => n < 300 || n % Math.ceil(n / 300) === 0 || n === N;

// ---------- DOM ----------
function h(tag, attrs = {}, ...kids) {
	const e = document.createElement(tag);
	for (const [k, v] of Object.entries(attrs)) k.startsWith('on') ? (e[k] = v) : e.setAttribute(k, v);
	e.append(...kids);
	return e;
}
function select(label, options, value, onchange) {
	const s = h('select');
	for (const o of options) s.append(o.group ? h('optgroup', { label: o.group }, ...o.items.map(([v, t]) => h('option', { value: v }, t))) : h('option', { value: o[0] }, o[1]));
	s.value = value; s.onchange = () => onchange(s.value);
	return h('label', {}, label + ' ', s);
}
const button = (text, onclick, cls = '') => h('button', { class: cls, onclick }, text);
const bar = (...kids) => h('div', { class: 'mc-bar' }, ...kids);
const row = (...cvs) => h('div', { class: 'mc-row' }, ...cvs.map(c => c.c));
function canvas(w, ht) {
	const c = document.createElement('canvas'), d = Math.min(window.devicePixelRatio || 1, 3);
	c.width = Math.round(w * d); c.height = Math.round(ht * d); c.style.width = w + 'px'; c.style.height = ht + 'px';
	const x = c.getContext('2d'); x.setTransform(d, 0, 0, d, 0, 0);
	return { c, x, w, h: ht, d };
}
function layer(cv) { const c = document.createElement('canvas'); c.width = cv.c.width; c.height = cv.c.height; const x = c.getContext('2d'); x.setTransform(cv.d, 0, 0, cv.d, 0, 0); return { c, x }; }
function dotAt(x, px, py, r, col, alpha = 1) { x.globalAlpha = alpha; x.fillStyle = col; x.beginPath(); x.arc(px, py, r, 0, 7); x.fill(); x.globalAlpha = 1; }

// ---------- plots ----------
function nice(a, b, n) {
	const p = 10 ** Math.floor(Math.log10((b - a) / n)), step = [1, 2, 2.5, 5, 10].map(m => m * p).find(s => (b - a) / s <= n + 0.5), out = [];
	for (let t = Math.ceil(a / step - 1e-9) * step; t <= b + 1e-9 * step; t += step) out.push(+t.toPrecision(10));
	return out;
}
function logticks([a, b]) { const out = []; for (let k = Math.ceil(Math.log10(a) - 1e-9); k <= Math.log10(b) + 1e-9; k++) out.push(10 ** k); return out; }
function ticklabel(t, log) { const k = Math.round(Math.log10(t)); return log && (k < -2 || k > 3) ? '10' + sup(k) : String(+t.toPrecision(log ? 3 : 6)); }
class Plot {
	constructor(cv, o) { Object.assign(this, { l: 56, r: 14, t: 30, b: 44, xlog: false, ylog: false, title: '', xlabel: '', ylabel: '', xticks: null, yticks: null }, o); this.cv = cv; this.x = cv.x; }
	get W() { return this.cv.w - this.l - this.r; }
	get H() { return this.cv.h - this.t - this.b; }
	X(v) { const f = this.xlog ? Math.log10 : z => z, a = f(this.xr[0]); return this.l + (f(v) - a) / (f(this.xr[1]) - a) * this.W; }
	Y(v) { const f = this.ylog ? Math.log10 : z => z, a = f(this.yr[0]); return this.t + this.H - (f(v) - a) / (f(this.yr[1]) - a) * this.H; }
	clear() { const x = this.x; x.save(); x.setTransform(this.cv.d, 0, 0, this.cv.d, 0, 0); x.fillStyle = '#fff'; x.fillRect(0, 0, this.cv.w, this.cv.h); x.restore(); }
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
		if (this.title) { x.font = '600 13px ' + FONT; x.textAlign = 'left'; x.textBaseline = 'alphabetic'; x.fillText(this.title, l, 17); }
	}
	clip(fn) { const x = this.x; x.save(); x.beginPath(); x.rect(this.l, this.t - 1, this.W + 1, this.H + 2); x.clip(); fn(); x.restore(); }
	line(xs, ys, col, lw = 1.6, dash = null) {
		const x = this.x; if (xs.length < 2) return;
		x.save(); x.strokeStyle = col; x.lineWidth = lw; x.lineJoin = 'round'; if (dash) x.setLineDash(dash);
		x.beginPath(); xs.forEach((v, i) => x.lineTo(this.X(v), this.Y(ys[i]))); x.stroke(); x.restore();
	}
	hline(y, col, lw) { this.line(this.xr, [y, y], col, lw); }
	band(y0, y1) { this.x.fillStyle = C.band; this.x.fillRect(this.l, this.Y(y1), this.W, this.Y(y0) - this.Y(y1)); }
	dot(v, w, col, r) { const x = this.x; dotAt(x, this.X(v), this.Y(w), r, col); x.strokeStyle = '#fff'; x.lineWidth = 0.8; x.stroke(); }
	text(s, px, py, col, align, size) {
		const x = this.x; x.font = size + 'px ' + FONT; x.textAlign = align; x.textBaseline = 'middle';
		x.lineWidth = 3.5; x.strokeStyle = '#fff'; x.strokeText(s, px, py); x.fillStyle = col; x.fillText(s, px, py);
	}
	legend(items) {
		const x = this.x; x.font = '12px ' + FONT;
		const w = Math.max(...items.map(i => x.measureText(i[0]).width)) + 36, x0 = this.l + this.W - w - 4, y0 = this.t + 4;
		x.fillStyle = 'rgba(255,255,255,0.88)'; x.fillRect(x0, y0, w, 18 * items.length + 6);
		items.forEach(([s, col, dash], i) => {
			const y = y0 + 12 + 18 * i;
			x.strokeStyle = col; x.lineWidth = 2; x.setLineDash(dash ? [5, 3] : []);
			x.beginPath(); x.moveTo(x0 + 4, y); x.lineTo(x0 + 24, y); x.stroke();
			x.setLineDash([]); x.fillStyle = C.ink; x.textAlign = 'left'; x.textBaseline = 'middle'; x.fillText(s, x0 + 30, y);
		});
	}
}

// ---------- animation ----------
// Play/pause and new-random-numbers buttons; w.step() returns false when the animation is complete.
function controls(root, invalidation, w) {
	let raf = null, on = false;
	const loop = () => { if (!on) return; if (w.step()) raf = requestAnimationFrame(loop); else stop(); };
	const start = () => { if (!on) { on = true; play.textContent = '❚❚ Pause'; raf = requestAnimationFrame(loop); } };
	const stop = () => { on = false; cancelAnimationFrame(raf); play.textContent = '▶ Play'; };
	const play = button('▶ Play', () => (on ? stop() : (w.done() && w.reset(), start())), 'mc-play');
	root.append(bar(play, button('↺ New random numbers', () => { w.reset(); start(); })));
	invalidation.then(stop);
	return { stop, get on() { return on; } };
}
// number of samples reached after the elapsed time: n grows exponentially, from 1 to N in T milliseconds
function clock(T) {
	let t0 = null;
	return { reset() { t0 = null; }, target(n, N) { const now = performance.now(); if (t0 === null) t0 = now - (n ? Math.log(n) / Math.log(N) * T : 0); return Math.min(N, Math.max(1, Math.floor(N ** Math.min(1, (now - t0) / T)))); } };
}

// ---------- regions ----------
function kochPolygon(L) {
	let P = [[0, 0], [0.5, Math.sqrt(3) / 2], [1, 0]]; const s = Math.sqrt(3) / 2;
	for (let k = 0; k < L; k++) P = P.flatMap((p, i) => {
		const q = P[(i + 1) % P.length], a = [p[0] + (q[0] - p[0]) / 3, p[1] + (q[1] - p[1]) / 3], v = [(q[0] - p[0]) / 3, (q[1] - p[1]) / 3];
		return [p, a, [a[0] + v[0] / 2 - s * v[1], a[1] + s * v[0] + v[1] / 2], [a[0] + v[0], a[1] + v[1]]];
	});
	return P;
}
function kochMask() {
	if (cache.koch) return cache.koch;
	const [[x0, x1], [y0, y1]] = REGIONS.koch.box, W = 1400, H = Math.round(W * (y1 - y0) / (x1 - x0));
	const x = h('canvas', { width: W, height: H }).getContext('2d');
	x.beginPath(); kochPolygon(7).forEach(([u, v]) => x.lineTo((u - x0) / (x1 - x0) * W, (y1 - v) / (y1 - y0) * H)); x.fill();
	const d = x.getImageData(0, 0, W, H).data, m = new Uint8Array(W * H);
	for (let i = 0; i < W * H; i++) m[i] = d[4 * i + 3] > 127;
	return (cache.koch = { m, W, H });
}
function inMandelbrot(cx, cy) {
	const q = (cx - 0.25) ** 2 + cy * cy;
	if (q * (q + cx - 0.25) <= 0.25 * cy * cy || (cx + 1) ** 2 + cy * cy <= 0.0625) return true;   // main cardioid and period-2 bulb
	let x = 0, y = 0;
	for (let i = 0; i < 500; i++) { const t = x * x - y * y + cx; y = 2 * x * y + cy; x = t; if (x * x + y * y > 4) return false; }
	return true;
}
const REGIONS = {
	koch: { name: 'Koch snowflake', d: 2, box: [[-0.04, 1.04], [-0.33, 0.91]], F: 0.69193, ref: '0.6919',
		inside(x, y) { const k = kochMask(), i = Math.floor((x + 0.04) / 1.08 * k.W), j = Math.floor((0.91 - y) / 1.24 * k.H); return i >= 0 && i < k.W && j >= 0 && j < k.H && k.m[j * k.W + i] === 1; } },
	mandel: { name: 'Mandelbrot set', d: 2, box: [[-2, 0.5], [-1.15, 1.15]], F: 1.5136, ref: '1.5136', inside: inMandelbrot },
	steinmetz: { name: 'Steinmetz solid (two crossing cylinders)', d: 3, box: [[-1, 1], [-1, 1], [-1, 1]], F: 16 / 3, ref: '16/3 = 5.333 (exact)', inside: (x, y, z) => y * y + z * z <= 1 && x * x + z * z <= 1 },
	torus: { name: 'Torus', d: 3, box: [[-1.4, 1.4], [-1.4, 1.4], [-0.4, 0.4]], F: 2 * Math.PI ** 2 * 0.16, ref: '2π² · 1 · 0.4² = 3.158 (exact)', inside: (x, y, z) => (Math.hypot(x, y) - 1) ** 2 + z * z <= 0.16 },
	disc: { name: 'Quarter of the unit disc', d: 2, box: [[0, 1], [0, 1]], F: Math.PI / 4, ref: 'π/4 = 0.7854 (exact)', inside: (x, y) => x * x + y * y <= 1 },
	ball: { name: 'Unit ball', d: 3, box: [[-1, 1], [-1, 1], [-1, 1]], F: 4 * Math.PI / 3, ref: '4π/3 = 4.189 (exact)', inside: (x, y, z) => x * x + y * y + z * z <= 1 }
};
const REGION_OPTIONS = [{ group: 'Two dimensions: area', items: [['koch', 'Koch snowflake'], ['mandel', 'Mandelbrot set'], ['disc', 'Quarter of the unit disc']] },
	{ group: 'Three dimensions: volume', items: [['steinmetz', 'Steinmetz solid'], ['torus', 'Torus'], ['ball', 'Unit ball']] }];
const vol = S => S.box.reduce((v, [a, b]) => v * (b - a), 1);
const drawPoint = S => S.box.map(([a, b]) => a + (b - a) * U());
const hits = (S, N) => { let c = 0; for (let i = 0; i < N; i++) if (S.inside(...drawPoint(S))) c++; return c; };
const word = S => S.d === 2 ? 'area' : 'volume';

// a two-dimensional region, filled, with its outline
function drawRegion(p, key) {
	const x = p.x;
	if (key === 'mandel') {
		const id = 'm' + p.cv.w + 'x' + p.cv.h;
		if (!cache[id]) {
			const W = Math.round(p.W * p.cv.d), H = Math.round(p.H * p.cv.d), c = h('canvas', { width: W, height: H }), img = new ImageData(W, H), ins = new Uint8Array(W * H);
			for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) ins[j * W + i] = inMandelbrot(-2 + (i + 0.5) / W * 2.5, 1.15 - (j + 0.5) / H * 2.3);
			for (let k = 0; k < W * H; k++) {
				if (!ins[k]) continue;
				const i = k % W, edge = i === 0 || i === W - 1 || k < W || k >= W * (H - 1) || !ins[k - 1] || !ins[k + 1] || !ins[k - W] || !ins[k + W];
				img.data.set(edge ? [68, 119, 170, 255] : [214, 226, 240, 255], 4 * k);
			}
			c.getContext('2d').putImageData(img, 0, 0); cache[id] = c;
		}
		x.drawImage(cache[id], p.l, p.t, p.W, p.H);
		return;
	}
	x.beginPath();
	if (key === 'koch') kochPolygon(5).forEach(([u, v]) => x.lineTo(p.X(u), p.Y(v)));
	else { x.moveTo(p.X(0), p.Y(0)); for (let t = 0; t <= 90; t++) x.lineTo(p.X(Math.cos(t * Math.PI / 180)), p.Y(Math.sin(t * Math.PI / 180))); }
	x.closePath(); x.fillStyle = C.sky; x.fill(); x.strokeStyle = C.blue; x.lineWidth = 1.3; x.stroke();
}
// points on the surface of a solid, drawn faintly so that its shape is visible before any sample is drawn
function surface(key) {
	if (cache['s' + key]) return cache['s' + key];
	const P = [], T = 2 * Math.PI;
	if (key === 'torus') for (let i = 0; i < 72; i++) for (let j = 0; j < 28; j++) { const u = T * i / 72, v = T * j / 28, r = 1 + 0.4 * Math.cos(v); P.push([r * Math.cos(u), r * Math.sin(u), 0.4 * Math.sin(v)]); }
	if (key === 'ball') for (let i = 0; i < 60; i++) for (let j = 1; j < 30; j++) { const u = T * i / 60, v = Math.PI * j / 30; P.push([Math.sin(v) * Math.cos(u), Math.sin(v) * Math.sin(u), Math.cos(v)]); }
	if (key === 'steinmetz') for (let i = 0; i < 90; i++) for (let j = 0; j <= 30; j++) {
		const t = T * i / 90, z = Math.sin(t), c = Math.cos(t), w = Math.abs(c) * (2 * j / 30 - 1);
		P.push([w, c, z], [c, w, z]);
	}
	return (cache['s' + key] = P);
}
// oblique projection of a solid onto the canvas; returns screen coordinates and depth
function projector(S, cv, view) {
	const sc = Math.min(cv.w, cv.h - 30) / (3 * Math.max(...S.box.map(([a, b]) => (b - a) / 2)));
	const ca = Math.cos(view.az), sa = Math.sin(view.az), ce = Math.cos(view.el), se = Math.sin(view.el);
	return (x, y, z) => { const u = x * ca - y * sa, v = x * sa + y * ca; return [cv.w / 2 + sc * u, (cv.h + 18) / 2 - sc * (z * ce - v * se), v * ce + z * se]; };
}
// the edges of the box: back edges dashed, front edges solid
function drawBox(cv, S, P, front) {
	const x = cv.x, V = [];
	for (const X of S.box[0]) for (const Y of S.box[1]) for (const Z of S.box[2]) V.push(P(X, Y, Z));
	x.strokeStyle = C.green; x.lineWidth = 1.2; x.setLineDash(front ? [] : [3, 3]);
	for (const [i, j] of [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]])
		if ((V[i][2] + V[j][2] < 0) === front) { x.beginPath(); x.moveTo(V[i][0], V[i][1]); x.lineTo(V[j][0], V[j][1]); x.stroke(); }
	x.setLineDash([]);
}

// ===================================================================== Figure 2.1: area or volume from random points
function area(root, o, invalidation) {
	let key = o.region, N = o.N, pL, layerA, acc, rej, n, nin, xs, hist, view = { az: 0.6, el: 0.42 }, drag = null;
	const L = canvas(320, 330), Rv = canvas(330, 330), read = h('div', { class: 'mc-read' }), time = clock(11000);
	const pR = new Plot(Rv, { xlog: true, title: 'the estimate after n points', xlabel: 'number of points n', ylabel: 'estimate' });
	root.append(bar(select('Region', REGION_OPTIONS, key, v => { key = v; reset(); }), select('Points N', [[1000, '1 000'], [10000, '10 000'], [100000, '100 000']], N, v => { N = +v; reset(); })), row(L, Rv));
	const ctl = controls(root, invalidation, { step, reset, done: () => n >= N });
	root.append(read);
	L.c.onmousedown = e => { drag = [e.clientX, e.clientY]; };
	window.addEventListener('mouseup', () => (drag = null));
	L.c.onmousemove = e => {
		if (!drag || REGIONS[key].d !== 3) return;
		view.az += (e.clientX - drag[0]) * 0.01; view.el = Math.max(-1.2, Math.min(1.2, view.el + (e.clientY - drag[1]) * 0.01)); drag = [e.clientX, e.clientY];
		if (!ctl.on) draw();
	};
	const rad = () => N <= 1000 ? 2.6 : N <= 10000 ? 1.3 : 0.8;
	function reset() {
		ctl?.stop(); time.reset();
		const S = REGIONS[key];
		n = 0; nin = 0; acc = []; rej = []; xs = []; hist = [];
		if (S.d === 2) {   // a square plot area scaled to the aspect ratio of the box
			const ar = (S.box[1][1] - S.box[1][0]) / (S.box[0][1] - S.box[0][0]), W = Math.min(300, 292 / ar);
			pL = new Plot(L, { xr: S.box[0], yr: S.box[1], l: (320 - W) / 2, r: (320 - W) / 2, t: 28, b: 302 - W * ar }); layerA = layer(L);
		}
		pR.xr = [1, N]; pR.yr = [0, Math.min(vol(S), 2 * S.F)];
		L.c.style.cursor = S.d === 3 ? 'grab' : 'default';
		draw();
	}
	function step() {
		const S = REGIONS[key], now = performance.now(), target = time.target(n, N);
		while (n < target) {
			const q = drawPoint(S), ins = S.inside(...q); n++;
			if (ins) { nin++; if (acc.length < 20000) acc.push(q); if (S.d === 2) dotAt(layerA.x, pL.X(q[0]), pL.Y(q[1]), rad(), C.orange, 0.9); }
			else { rej.push([q, now]); if (rej.length > 300) rej.shift(); }
			xs.push(+ins); if (xs.length > 28) xs.shift();
			if (record(n, N)) hist.push([n, vol(S) * nin / n]);
		}
		draw();
		return n < N || rej.some(r => now - r[1] < 700);
	}
	function draw() {
		const S = REGIONS[key], V = vol(S), now = performance.now(), x = L.x;
		const fade = (draw) => { for (const [q, t] of rej) { const a = 1 - (now - t) / 700; if (a > 0) draw(q, a); } };
		x.save(); x.setTransform(L.d, 0, 0, L.d, 0, 0); x.fillStyle = '#fff'; x.fillRect(0, 0, L.w, L.h);
		if (S.d === 2) {
			drawRegion(pL, key);
			x.drawImage(layerA.c, 0, 0, L.w, L.h);
			x.strokeStyle = C.green; x.lineWidth = 1.4; x.strokeRect(pL.l, pL.t, pL.W, pL.H);
			fade((q, a) => dotAt(x, pL.X(q[0]), pL.Y(q[1]), rad() + 0.8, C.red, a));
		} else {
			const P = projector(S, L, view), r = N <= 1000 ? 2.4 : N <= 10000 ? 1.7 : 1.2;
			drawBox(L, S, P, false);
			for (const q of surface(key)) { const [u, v, dep] = P(...q); x.globalAlpha = dep < 0 ? 0.55 : 0.18; x.fillStyle = C.blue; x.fillRect(u - 0.7, v - 0.7, 1.4, 1.4); }
			x.fillStyle = C.orange;
			for (const [u, v, dep] of acc.map(q => P(...q)).sort((a, b) => b[2] - a[2])) { x.globalAlpha = 0.45 + 0.4 * Math.max(-1, Math.min(1, -dep)); x.fillRect(u - r / 2, v - r / 2, r, r); }
			x.globalAlpha = 1; drawBox(L, S, P, true);
			fade((q, a) => { const [u, v] = P(...q); dotAt(x, u, v, r + 1, C.red, a); });
			x.font = '11.5px ' + FONT; x.fillStyle = '#777'; x.textAlign = 'left'; x.fillText('drag to rotate', 10, L.h - 10);
		}
		x.font = '600 13px ' + FONT; x.fillStyle = C.ink; x.textAlign = 'left'; x.fillText(S.name, S.d === 2 ? pL.l : 10, 17);
		x.restore();
		pR.clear(); pR.axes();
		pR.clip(() => { pR.hline(S.F, C.blue, 1.8); pR.line(hist.map(a => a[0]), hist.map(a => a[1]), C.orange, 1.8); if (n) pR.dot(n, V * nin / n, C.orange, 3.5); });
		pR.legend([['estimate', C.orange], ['reference value', C.blue]]);
		const Vs = fmt(V, 4), ni = '<i>n</i><sub>inside</sub>';
		read.innerHTML = n === 0 ? `Box: ${word(S)} ${span(C.green, `<i>V</i> = ${Vs}`)}. Press ▶ to draw random points in the box: ${span(C.orange, 'orange')} points lie inside the ${S.d === 2 ? 'region' : 'solid'} and are kept; ${span(C.red, 'red')} points lie outside and are shown briefly.` :
			`<div><i>n</i> = <b>${sep(n)}</b> points, of which ${ni} = <b>${sep(nin)}</b>. Indicators of the last points (1 = inside, 0 = outside): <span class="mc-x">${xs.map(v => span(v ? C.orange : C.red, v)).join(' ')}</span></div>` +
			`<div>Estimate of the ${word(S)}: ${span(C.green, '<i>V</i>')} · ${span(C.orange, ni + ' / <i>n</i>')} = ${span(C.green, Vs)} · ${span(C.orange, sep(nin) + ' / ' + sep(n))} = <b style="color:${C.orange}">${fmt(V * nin / n, 4)}</b>. Reference value: ${span(C.blue, S.ref)}.</div>`;
	}
	reset();
}

// ===================================================================== Figure 3.1: law of large numbers
function lln(root, o, invalidation) {
	let key = o.region, eps = 0.02, n, hits_, est, kk;
	const R = 30, N = 100000, ns = [...new Set(Array.from({ length: 240 }, (_, k) => Math.round(10 ** (5 * k / 239))))], time = clock(12000);
	const A = canvas(330, 320), B = canvas(320, 320);
	root.append(bar(select('Region', REGION_OPTIONS, key, v => { key = v; reset(); }),
		select('Band ±ε', [[0.01, 'ε = 1 % of the reference value'], [0.02, 'ε = 2 %'], [0.05, 'ε = 5 %']], eps, v => { eps = +v; draw(); })), row(A, B));
	const ctl = controls(root, invalidation, { step, reset, done: () => n >= N });
	const pA = new Plot(A, { xlog: true, title: 'Weak law: 30 runs, compared at the same n', xlabel: 'number of points n', ylabel: 'estimate' });
	const pB = new Plot(B, { xlog: true, title: 'Strong law: one run, followed over n', xlabel: 'number of points n', ylabel: 'estimate', l: 52 });
	function reset() { ctl?.stop(); time.reset(); n = 0; kk = 0; hits_ = new Array(R).fill(0); est = Array.from({ length: R }, () => []); draw(); }
	function step() {
		const S = REGIONS[key], target = time.target(n, N);
		while (n < target) {   // advance all runs to the next recorded n
			const m = Math.min(target, ns[kk]);
			for (let r = 0; r < R; r++) hits_[r] += hits(S, m - n);
			n = m; if (n === ns[kk]) { for (let r = 0; r < R; r++) est[r].push(vol(S) * hits_[r] / n); kk++; }
		}
		draw(); return n < N;
	}
	function draw() {
		const F0 = REGIONS[key].F, w = Math.max(6 * eps, 0.12), lo = F0 * (1 - w), hi = F0 * (1 + w), e = eps * F0, xs = ns.slice(0, kk), clamp = v => Math.max(lo, Math.min(hi, v));
		for (const p of [pA, pB]) { p.xr = [1, N]; p.yr = [lo, hi]; p.clear(); p.axes(); }
		pA.clip(() => {
			pA.band(F0 - e, F0 + e); pA.hline(F0, C.blue, 1.4);
			for (let r = R - 1; r >= 0; r--) pA.line(xs, est[r], C.pale, 1);
			if (n) { const m = ns[kk - 1]; pA.line([m, m], pA.yr, '#777', 1, [3, 3]); est.forEach(a => { const v = a[a.length - 1]; pA.dot(m, clamp(v), Math.abs(v - F0) > e ? C.red : C.orange, 3.4); }); }
		});
		pB.clip(() => { pB.hline(F0, C.blue, 1.6); pB.line(xs, est[0], C.orange, 1.9); if (n) pB.dot(xs[kk - 1], clamp(est[0][kk - 1]), C.orange, 3.6); });
		pB.legend([['first run', C.orange], ['reference value', C.blue]]);
	}
	reset();
}

// ===================================================================== integrand and densities of Sections 4 and 5
const planck = x => x <= 0 ? 0 : x < 1e-8 ? x * x : x ** 3 / Math.expm1(x);
function simpson(f, a, b, m = 20000) { const hh = (b - a) / m; let s = f(a) + f(b); for (let i = 1; i < m; i++) s += (i % 2 ? 4 : 2) * f(a + i * hh); return s * hh / 3; }
const PLANCK_F = simpson(planck, 0, 15);
const npdf = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
// densities for the Planck integrand on [0, 15]: sampler and density
const PROPOSALS = {
	unif: { name: 'uniform on [0, 15]', draw: () => 15 * U(), q: x => (x >= 0 && x <= 15 ? 1 / 15 : 0) },
	gamma: { name: 'q(x) = x³e⁻ˣ/6', draw: () => expo() + expo() + expo() + expo(), q: x => (x > 0 ? x ** 3 * Math.exp(-x) / 6 : 0) },
	expo: { name: 'q(x) = e⁻ˣ', draw: expo, q: x => (x >= 0 ? Math.exp(-x) : 0) },
	narrow: { name: 'normal, mean 2.8, sd 1', draw: () => 2.8 + gauss(), q: x => npdf(x, 2.8, 1) },
	short: { name: 'uniform on [0, 5]', draw: () => 5 * U(), q: x => (x >= 0 && x <= 5 ? 0.2 : 0) }
};
const weight = (P, x) => (x < 0 || x > 15 || !(P.q(x) > 0) ? 0 : planck(x) / P.q(x));

// ===================================================================== Figure 4.1: the three methods
function steps(root, o, invalidation) {
	let st = o.step, prop = 'gamma', n, sum, sumU, nin, lay, rej, hist, histU;
	const N = 2000, L = canvas(360, 320), Rv = canvas(290, 320), read = h('div', { class: 'mc-read' }), time = clock(10000);
	const tabs = h('div', { class: 'mc-tabs' }, ...['1  Points in a box', '2  Heights instead of hits', '3  Points from a density q'].map((t, i) => button(t, () => { st = i + 1; reset(); })));
	const propSel = select('Density q', Object.entries(PROPOSALS).map(([k, P]) => [k, P.name]), prop, v => { prop = v; reset(); });
	root.append(tabs, bar(propSel), row(L, Rv));
	const ctl = controls(root, invalidation, { step, reset, done: () => n >= N });
	root.append(read);
	const pL = new Plot(L, { xr: [0, 15], yr: [-0.32, 1.62], xlabel: 'x', ylabel: 'f(x)', yticks: [0, 0.5, 1, 1.5], l: 46 });
	const pR = new Plot(Rv, { xlog: true, xr: [1, N], yr: [2, 11], title: 'the estimate after n samples', xlabel: 'number of samples n', ylabel: 'estimate', l: 46 });
	const xs = Array.from({ length: 301 }, (_, i) => i / 20), fs = xs.map(planck);
	function reset() {
		ctl?.stop(); time.reset();
		[...tabs.children].forEach((b, i) => b.classList.toggle('on', i + 1 === st));
		propSel.style.display = st === 3 ? '' : 'none';
		n = 0; sum = 0; sumU = 0; nin = 0; rej = []; hist = []; histU = []; lay = layer(L);
		draw();
	}
	function step() {
		const now = performance.now(), target = time.target(n, N), x = lay.x;
		const stroke = (col, alpha, u, y0, y1) => { x.strokeStyle = col; x.globalAlpha = alpha; x.lineWidth = 1; x.beginPath(); x.moveTo(pL.X(u), pL.Y(y0)); x.lineTo(pL.X(u), pL.Y(y1)); x.stroke(); x.globalAlpha = 1; };
		while (n < target) {
			n++;
			if (st === 1) {   // a point in the box [0, 15] × [0, 1.5]
				const u = 15 * U(), v = 1.5 * U(), ins = v < planck(u);
				if (ins) { nin++; sum += 22.5; dotAt(x, pL.X(u), pL.Y(v), 1.9, C.orange); } else { rej.push([u, v, now]); if (rej.length > 200) rej.shift(); }
			} else if (st === 2) {   // a position and the height of f there
				const u = 15 * U(), f = planck(u); sum += 15 * f;
				stroke(C.purple, 0.18, u, 0, f); dotAt(x, pL.X(u), pL.Y(f), 1.8, C.orange, 0.9);
			} else {   // a sample from q, and a uniform sample for comparison
				const P = PROPOSALS[prop], u = P.draw(); sum += weight(P, u); sumU += weight(PROPOSALS.unif, 15 * U());
				if (u >= 0 && u <= 15) stroke(C.orange, 0.25, u, -0.08, -0.26);
			}
			if (record(n, N)) { hist.push([n, sum / n]); if (st === 3) histU.push([n, sumU / n]); }
		}
		draw(); return n < N || rej.some(r => now - r[2] < 700);
	}
	function draw() {
		const now = performance.now(), x = L.x;
		pL.clear(); pL.axes();
		x.beginPath(); x.moveTo(pL.X(0), pL.Y(0)); xs.forEach((u, i) => x.lineTo(pL.X(u), pL.Y(fs[i]))); x.lineTo(pL.X(15), pL.Y(0)); x.fillStyle = C.sky; x.fill();
		if (st === 1) { x.strokeStyle = C.green; x.lineWidth = 1.4; x.strokeRect(pL.X(0), pL.Y(1.5), pL.X(15) - pL.X(0), pL.Y(0) - pL.Y(1.5)); pL.text('box: V = 15 × 1.5 = 22.5', pL.X(15) - 4, pL.Y(1.5) - 9, C.green, 'right', 11.5); }
		if (st === 2) { pL.line([0, 15], [PLANCK_F / 15, PLANCK_F / 15], C.blue, 1.4, [5, 3]); pL.text('exact average height F/15', pL.X(15) - 4, pL.Y(PLANCK_F / 15) - 9, C.blue, 'right', 11.5); }
		x.drawImage(lay.c, 0, 0, L.w, L.h);
		pL.line(xs, fs, C.blue, 2);
		if (st === 1) for (const [u, v, t] of rej) { const a = 1 - (now - t) / 700; if (a > 0) dotAt(x, pL.X(u), pL.Y(v), 2.4, C.red, a); }
		if (st === 2 && n) pL.line([0, 15], [sum / n / 15, sum / n / 15], C.purple, 2);
		if (st === 3) {
			const qs = xs.map(PROPOSALS[prop].q), m = Math.max(...qs);
			pL.line(xs, qs.map(q => q / m * 1.4), C.green, 1.8, [6, 3]);
			pL.text('q(x), scaled', pL.X(xs[qs.indexOf(m)]) + 6, pL.Y(1.4) - 2, C.green, 'left', 11.5);
			pL.text('samples xᵢ ~ q', pL.X(15) - 2, pL.Y(-0.17), C.orange, 'right', 11);
		}
		pL.text('f(x) = x³/(eˣ − 1)', pL.X(4.6), pL.Y(1.08), C.blue, 'left', 12);
		const cmp = st === 3 && prop !== 'unif';
		pR.clear(); pR.axes();
		pR.clip(() => { pR.hline(PLANCK_F, C.blue, 1.8); if (cmp) pR.line(histU.map(a => a[0]), histU.map(a => a[1]), '#a9a9a9', 1.5); pR.line(hist.map(a => a[0]), hist.map(a => a[1]), C.orange, 1.9); });
		pR.legend(cmp ? [['samples from q', C.orange], ['uniform samples', '#a9a9a9'], ['F', C.blue]] : [['estimate', C.orange], ['F', C.blue]]);
		const th = sum / n, g = s => span(C.green, s), or = s => span(C.orange, s), pu = s => span(C.purple, s), est = `<b style="color:${C.orange}">${fmt(th, 4)}</b>`;
		const tail = `Exact: ${span(C.blue, `<i>F</i> = ${fmt(PLANCK_F, 5)}`)}.`;
		read.innerHTML = !n ? 'Press ▶ to draw the samples.' :
			st === 1 ? `<i>n</i> = <b>${sep(n)}</b>, of which <i>n</i><sub>inside</sub> = ${sep(nin)} lie below the curve. Estimate: ${g('<i>V</i>')} · ${or('<i>n</i><sub>inside</sub>/<i>n</i>')} = ${g('22.5')} · ${or(sep(nin) + '/' + sep(n))} = ${est}. ${tail}` :
			st === 2 ? `<i>n</i> = <b>${sep(n)}</b>. Average height of the samples: ${pu('⟨<i>f</i>⟩ = ' + fmt(th / 15, 4))}. Estimate: ${g('(<i>b</i> − <i>a</i>)')} · ${pu('⟨<i>f</i>⟩')} = ${g('15')} · ${pu(fmt(th / 15, 4))} = ${est}. ${tail}` :
			`<i>n</i> = <b>${sep(n)}</b>. Estimate: (1/<i>n</i>) Σ <i>f</i>(<i>x</i><sub>i</sub>)/<i>q</i>(<i>x</i><sub>i</sub>) = ${est}${prop !== 'unif' ? `; with uniform samples: ${fmt(sumU / n, 4)}` : ''}. ${tail}`;
	}
	reset();
}

// ===================================================================== Figure 5.1: repeated computations
function repeat(root, o, invalidation) {
	let key = o.region, runs, drops, tnext;
	const Ns = [100, 1000, 10000], MAXR = 150, cv = canvas(650, 300), read = h('div', { class: 'mc-read' });
	root.append(bar(select('Region', REGION_OPTIONS, key, v => { key = v; reset(); })), row(cv));
	const ctl = controls(root, invalidation, { step, reset, done: () => runs[0].length >= MAXR });
	root.append(read);
	const p = new Plot(cv, { l: 104, b: 44, t: 12, yr: [0, 3], yticks: [] });
	const sd = a => { const m = a.reduce((s, v) => s + v, 0) / a.length; return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)); };
	function reset() { ctl?.stop(); runs = Ns.map(() => []); drops = []; tnext = 0; draw(); }
	function step() {   // one new computation for each N, at first slowly, then faster
		const S = REGIONS[key], now = performance.now(), R = runs[0].length;
		if (now >= tnext && R < MAXR) {
			Ns.forEach((N, j) => { const v = vol(S) * hits(S, N) / N; runs[j].push(v); drops.push([j, v, now]); });
			tnext = now + (R < 8 ? 650 : R < 30 ? 220 : 60);
		}
		draw(); return runs[0].length < MAXR || drops.some(d => now - d[2] < 400);
	}
	function draw() {
		const S = REGIONS[key], V = vol(S), pr = S.F / V, se = V * Math.sqrt(pr * (1 - pr) / 100), lo = S.F - 3.6 * se, hi = S.F + 3.6 * se, now = performance.now();
		p.xr = [lo, hi]; p.xlabel = 'estimate of the ' + word(S); p.clear(); p.axes();
		const x = p.x, rowH = p.H / 3, nb = 90, bin = v => Math.max(0, Math.min(nb - 1, Math.floor((v - lo) / (hi - lo) * nb)));
		p.line([S.F, S.F], [0, 3], C.blue, 1.6);
		Ns.forEach((N, j) => {   // a dot plot of the results for this N; new dots fall into place
			const base = p.t + rowH * (j + 1) - 4, stack = new Array(nb).fill(0), counts = new Array(nb).fill(0);
			x.strokeStyle = '#ddd'; x.lineWidth = 1; x.beginPath(); x.moveTo(p.l, base + 1); x.lineTo(p.l + p.W, base + 1); x.stroke();
			x.fillStyle = C.ink; x.font = '12.5px ' + FONT; x.textAlign = 'right'; x.textBaseline = 'middle'; x.fillText('N = ' + sep(N), p.l - 10, base - rowH / 2 + 4);
			runs[j].forEach(v => counts[bin(v)]++);
			const dy = Math.min(5.5, (rowH - 10) / Math.max(1, ...counts)), r = Math.min(2.6, dy / 2 + 0.3);
			runs[j].forEach((v, i) => {
				const b = bin(v), age = now - (drops.find(d => d[0] === j && d[1] === v) || [0, 0, -1e9])[2];
				let cy = base - r - stack[b]++ * dy;
				if (age < 400) cy = base - rowH + (cy - base + rowH) * (age / 400) ** 2;
				dotAt(x, p.l + (b + 0.5) / nb * p.W, cy, r, i === runs[j].length - 1 ? C.red : C.orange);
			});
		});
		const R = runs[0].length;
		read.innerHTML = !R ? `Each press of ▶ repeats the computation of Figure 2.1 for the ${S.name.toLowerCase()} again and again, every time with new random points, for three values of <i>N</i>. Each dot is the result of one computation.` :
			`${R} computations; the newest is red. ` + (R > 2 ? 'Standard deviation of the results: ' + Ns.map((N, j) => `<i>N</i> = ${sep(N)}: <b>${fmt(sd(runs[j]), 2)}</b>`).join(', ') + '.' : '') + ` Reference value: ${span(C.blue, S.ref)}.`;
	}
	reset();
}

// ===================================================================== Figure 5.3: distribution of the estimates, without and with a density q
const EXAMPLES = {
	planck: { name: '∫₀¹⁵ x³/(eˣ − 1) dx', F: PLANCK_F, xr: [0, 15], f: planck, base: PROPOSALS.unif,
		props: Object.fromEntries(['gamma', 'expo', 'narrow', 'short'].map(k => [k, PROPOSALS[k]])) },
	cube: { name: '∫₀¹ x³ dx = 1/4', F: 0.25, xr: [0, 1], f: x => x ** 3, base: { draw: U, q: x => (x >= 0 && x <= 1 ? 1 : 0) },
		props: Object.fromEntries([1, 2, 3].map(a => ['a' + a, { name: `q(x) = ${a + 1}x${a > 1 ? '²³'[a - 2] : ''}`, draw: () => U() ** (1 / (a + 1)), q: x => (x > 0 && x <= 1 ? (a + 1) * x ** a : 0) }])) }
};
// one computation of θ_N; also returns the first `keep` samples
function runOnce(E, P, N, keep) {
	let s = 0; const xs = [];
	for (let i = 0; i < N; i++) { const x = P.draw(), q = P.q(x); if (x >= E.xr[0] && x <= E.xr[1] && q > 0) s += E.f(x) / q; if (i < keep) xs.push(x); }
	return [s / N, xs];
}
function spread(root, o, invalidation) {
	let ex = o.example, pk, N = 100, A, B, xa, xb, lo, hi, t0;
	const L = canvas(240, 330), cv = canvas(410, 330), read = h('div', { class: 'mc-read' }), MAXR = 2000, propHolder = h('span');
	const makeProp = () => { pk = Object.keys(EXAMPLES[ex].props)[0]; propHolder.replaceChildren(select('Density q', Object.entries(EXAMPLES[ex].props).map(([k, P]) => [k, P.name]), pk, v => { pk = v; reset(); })); };
	root.append(bar(select('Integral', Object.entries(EXAMPLES).map(([k, E]) => [k, E.name]), ex, v => { ex = v; makeProp(); reset(); }),
		propHolder, select('N', [[100, '100'], [1000, '1 000']], N, v => { N = +v; reset(); })), row(L, cv));
	makeProp();
	const ctl = controls(root, invalidation, { step, reset, done: () => A.length >= MAXR });
	root.append(read);
	const pL = new Plot(L, { l: 36, r: 8, t: 30, b: 44, title: 'integrand and densities', xlabel: 'x', yticks: [] });
	const p = new Plot(cv, { l: 104, r: 10, t: 14, b: 44, yr: [0, 2], yticks: [], xlabel: 'estimate θ_N' });
	const stats = D => { const m = D.reduce((s, v) => s + v, 0) / D.length; return [m, Math.sqrt(D.reduce((s, v) => s + (v - m) ** 2, 0) / (D.length - 1))]; };
	function reset() {   // the histogram range covers 99.6 % of 600 trial computations
		ctl?.stop(); A = []; B = []; xa = []; xb = []; t0 = performance.now();
		const E = EXAMPLES[ex], all = [];
		for (let i = 0; i < 300; i++) all.push(runOnce(E, E.base, N, 0)[0], runOnce(E, E.props[pk], N, 0)[0]);
		all.sort((a, b) => a - b); const q = f => all[Math.floor(f * (all.length - 1))];
		lo = Math.min(q(0.002), E.F); hi = Math.max(q(0.998), E.F); const pad = 0.06 * (hi - lo || 1); lo -= pad; hi += pad;
		draw();
	}
	function step() {   // computations at a rate that starts at 5 per second and then accelerates
		const E = EXAMPLES[ex], P = E.props[pk], s = (performance.now() - t0) / 1000;
		const want = Math.min(MAXR, Math.floor(A.length < 20 ? s * 5 : 20 + (s - 4) ** 2 * 25));
		while (A.length < want) { const a = runOnce(E, E.base, N, 40), b = runOnce(E, P, N, 40); A.push(a[0]); B.push(b[0]); xa = a[1]; xb = b[1]; }
		draw(); return A.length < MAXR;
	}
	function draw() {
		const E = EXAMPLES[ex], P = E.props[pk], x = L.x;
		// left: the integrand (its area is the integral) and the two densities, scaled by the same factor
		const xs = Array.from({ length: 301 }, (_, i) => E.xr[0] + (E.xr[1] - E.xr[0]) * i / 300), fs = xs.map(E.f), fm = Math.max(...fs);
		const qa = xs.map(E.base.q), qb = xs.map(P.q), k = 0.95 * fm / Math.max(...qa, ...qb.filter(isFinite));
		pL.xr = E.xr; pL.yr = [-0.22 * fm, 1.08 * fm]; pL.clear(); pL.axes();
		x.beginPath(); x.moveTo(pL.X(xs[0]), pL.Y(0)); xs.forEach((u, i) => x.lineTo(pL.X(u), pL.Y(fs[i]))); x.lineTo(pL.X(xs[300]), pL.Y(0)); x.fillStyle = C.sky; x.fill();
		pL.line(xs, fs, C.blue, 2);
		pL.line(xs, qa.map(v => v * k), '#9a9a9a', 1.8, [6, 3]); pL.line(xs, qb.map(v => v * k), C.orange, 1.8, [6, 3]);
		const tick = (u, y0, col) => { if (u < E.xr[0] || u > E.xr[1]) return; x.strokeStyle = col; x.globalAlpha = 0.6; x.lineWidth = 1; x.beginPath(); x.moveTo(pL.X(u), pL.Y(y0)); x.lineTo(pL.X(u), pL.Y(y0 - 0.07 * fm)); x.stroke(); x.globalAlpha = 1; };
		xa.forEach(u => tick(u, -0.03 * fm, '#9a9a9a')); xb.forEach(u => tick(u, -0.12 * fm, C.orange));
		pL.legend([['f: area = integral', C.blue], ['density without q', '#9a9a9a', true], ['q', C.orange, true]]);
		// right: histograms of the estimates
		p.xr = [lo, hi]; p.clear(); p.axes();
		const y = p.x, nb = 60, rowH = p.H / 2;
		[[A, '#9a9a9a', 'without q'], [B, C.orange, 'with q']].forEach(([D, col, label], j) => {
			const base = p.t + rowH * (j + 1) - 3, cnt = new Array(nb).fill(0);
			D.forEach(v => { const b = Math.floor((v - lo) / (hi - lo) * nb); if (b >= 0 && b < nb) cnt[b]++; });
			const m = Math.max(1, ...cnt);
			y.fillStyle = col; cnt.forEach((c, b) => { if (c) { const hh = c / m * (rowH - 14); y.fillRect(p.l + b / nb * p.W + 0.5, base - hh, p.W / nb - 1, hh); } });
			y.strokeStyle = '#ccc'; y.lineWidth = 1; y.beginPath(); y.moveTo(p.l, base + 0.5); y.lineTo(p.l + p.W, base + 0.5); y.stroke();
			y.fillStyle = C.ink; y.font = '12.5px ' + FONT; y.textAlign = 'right'; y.textBaseline = 'middle'; y.fillText(label, p.l - 10, base - rowH / 2);
		});
		p.line([E.F, E.F], [0, 2], C.blue, 1.8);
		const exact = `Exact value: ${span(C.blue, fmt(E.F, 5))}.`;
		if (A.length < 3) { read.innerHTML = `Each press of ▶ computes θ<sub>N</sub> with <i>N</i> = ${sep(N)} samples again and again with new random numbers, once with samples from the density without <i>q</i> (grey) and once with samples from <i>q</i> (orange). The ticks below the left panel are the samples of the latest computation. ${exact}`; return; }
		const [ma, sa] = stats(A), [mb, sb] = stats(B);
		read.innerHTML = `${sep(A.length)} computations with <i>N</i> = ${sep(N)}. Without <i>q</i>: mean <b>${fmt(ma, 4)}</b>, standard deviation <b>${fmt(sa, 3)}</b>. With <i>q</i>: mean <b style="color:${C.orange}">${fmt(mb, 4)}</b>, standard deviation <b style="color:${C.orange}">${sb < 1e-12 ? '0' : fmt(sb, 3)}</b>. ${exact}`;
	}
	reset();
}

// ===================================================================== Figure 6.1: the volume of the unit ball in d dimensions
const ballVol = d => d === 0 ? 1 : d === 1 ? 2 : 2 * Math.PI / d * ballVol(d - 2);
function ball(root, o, invalidation) {
	let d = o.d, N = 100000, n, nin, hist;
	const L = canvas(300, 320), Rv = canvas(350, 320), read = h('div', { class: 'mc-read' }), time = clock(8000);
	const sl = h('input', { type: 'range', min: 1, max: 20, value: d }), dv = h('b', {}, String(d));
	sl.oninput = () => { d = +sl.value; dv.textContent = d; reset(); };
	root.append(bar(h('label', {}, 'dimension d ', sl, ' ', dv), select('Points N', [[10000, '10 000'], [100000, '100 000'], [1000000, '1 000 000']], N, v => { N = +v; reset(); })), row(L, Rv));
	const ctl = controls(root, invalidation, { step, reset, done: () => n >= N });
	root.append(read);
	const pL = new Plot(L, { xr: [0.4, 20.6], yr: [1e-9, 1.5], ylog: true, title: 'fraction of the ball inside the cube', xlabel: 'dimension d', ylabel: 'fraction p', xticks: [1, 5, 10, 15, 20], l: 52 });
	const pR = new Plot(Rv, { xlog: true, yr: [0, 2.5], title: 'estimate ÷ exact volume', xlabel: 'number of points n', ylabel: 'ratio', l: 46 });
	function reset() { ctl?.stop(); time.reset(); n = 0; nin = 0; hist = []; draw(); }
	function step() {
		const target = time.target(n, N), ratio = 2 ** d / ballVol(d);
		while (n < target) {
			let r = 0; for (let k = 0; k < d && r <= 1; k++) r += (2 * U() - 1) ** 2;
			n++; if (r <= 1) nin++;
			if (record(n, N)) hist.push([n, ratio * nin / n]);
		}
		draw(); return n < N;
	}
	function draw() {
		const x = L.x, V = 2 ** d, ex = ballVol(d), est = n ? V * nin / n : 0;
		pL.clear(); pL.axes();
		for (let k = 1; k <= 20; k++) { const p = ballVol(k) / 2 ** k; x.fillStyle = k === d ? C.red : C.blue; x.globalAlpha = k === d ? 0.9 : 0.55; x.fillRect(pL.X(k - 0.38), pL.Y(p), pL.X(k + 0.38) - pL.X(k - 0.38), pL.Y(1e-9) - pL.Y(p)); }
		x.globalAlpha = 1;
		pL.line([0.4, 20.6], [1 / N, 1 / N], C.ink, 1.2, [5, 3]);
		pL.text('1/N', pL.X(20.5), pL.Y(1 / N) - 9, C.ink, 'right', 11.5);
		pR.xr = [1, N]; pR.clear(); pR.axes();
		pR.clip(() => { pR.hline(1, C.blue, 1.8); pR.line(hist.map(a => a[0]), hist.map(a => a[1]), C.orange, 1.9); });
		pR.legend([['estimate ÷ exact', C.orange]]);
		read.innerHTML = `<div>Cube [−1, 1]<sup>${d}</sup> of volume ${span(C.green, `<i>V</i> = 2<sup>${d}</sup> = ${sep(V)}`)}; exact volume of the ball: ${span(C.blue, fmt(ex, 4))}; fraction <i>p</i> = ${fmt(ex / V, 3)}; expected number of points inside: <i>N p</i> = ${N * ex / V >= 10 ? sep(N * ex / V) : fmt(N * ex / V, 2)}.</div>` +
			(n ? `<div><i>n</i> = <b>${sep(n)}</b> points, of which <b>${sep(nin)}</b> ${nin === 1 ? 'lies' : 'lie'} inside. Estimate: <b style="color:${C.orange}">${fmt(est, 4)}</b>; relative error ${nin ? fmt(100 * Math.abs(est / ex - 1), 2) + ' %' : '100 %'}.</div>` : '<div>Press ▶.</div>');
	}
	reset();
}

return { area, lln, steps, repeat, spread, ball };
})();
"""
end;

# ╔═╡ c4cd077f-addf-5a3a-a069-ed4164877861
mc_library()

# ╔═╡ 54bbf553-aa95-585d-8596-0a7ae075cec3
md"""
## 2. Areas and volumes from random points

The Koch snowflake (Fig. 2.1) has a boundary of infinite length, yet it has a finite area. The Mandelbrot set: its boundary is so irregular that its area is known only from numerical computation. Shapes like these generally have no elementary area formula, but their areas can still be estimated with random points. Scatter points over a region that contains the shape, and the fraction that land inside it approximates the shape’s share of that region.

Let ``S`` be a region of unknown size ``\textcolor{#4477AA}{F}``, enclosed in a box of known size ``\textcolor{#228833}{V}``. A point drawn uniformly in the box falls in ``S`` with probability ``\textcolor{#4477AA}{F}/\textcolor{#228833}{V}``. Of ``N`` independent points, the fraction that falls in ``S`` approximates this probability, which gives

**(1) Size of a region from random points**
```math
\textcolor{#4477AA}{F} \;\approx\; \textcolor{#228833}{V} \cdot \textcolor{#EE7733}{\frac{N_{\text{inside}}}{N}} .
```

The method requires only a check that decides whether a point lies in ``S``. It applies without change to volumes in three or more dimensions.

$(pseudo(["N_inside ← 0", "for i = 1, …, N", "    draw a point xᵢ uniformly in the box", "    if xᵢ lies in S:  N_inside ← N_inside + 1", "return V · N_inside / N"]; title = "Size of a region from random points"))
"""

# ╔═╡ 7360eddf-93e2-5585-b0d6-899f01fa2622
widget("area"; region = "koch", N = 10_000, caption = md"**Figure 2.1.** Left: a region (blue) in its box (green). Points are drawn uniformly in the box, one at a time. A point inside the region is orange; a point outside is red. Right: the estimate (1) after each point, on a logarithmic axis for ``n``. Each run uses new random numbers.")

# ╔═╡ dddd9d65-0556-5dfa-8f37-ed9dc01b63bb
widget("lln"; region = "koch", caption = md"**Figure 3.1.** Thirty independent repetitions of the computation of Figure 2.1, each with ``N = 100\,000`` points. Left (weak law): all thirty runs and the band of width ``\pm\,\varepsilon`` around the reference value (blue). The weak law (3) states that, for every fixed ``\varepsilon``, the probability of a red dot tends to zero as ``n`` grows. Right (strong law): the first run alone. The strong law (4) states that, with probability one, the run converges to the reference value (blue line).")

# ╔═╡ d4a6bc2a-8306-52c7-a4f1-a2d60e89cc07
widget("steps"; step = 1, caption = md"**Figure 4.1.** The integral ``F = \int_0^{15} x^3/(e^x - 1)\,dx`` computed in three methods; select a method above the figure. Method 1: points uniform in the box (green). Method 2: each sample contributes the height ``f(x_i)`` (purple line, orange dot); the purple horizontal line is the average height ``\langle f \rangle`` of the samples, the dashed blue line the exact average height. Method 3: samples drawn from a density ``q`` (green, scaled to the height of the plot). Right: the estimate after ``n`` samples; in method 3, grey shows uniform samples for comparison.")

# ╔═╡ d2f64e99-a55e-4b5c-a0e5-54dd0b3a815e
md"""
### 4.2 The Monte Carlo estimator

Section 4 can be summarized into one formula. **Every integral can be computed in this way**: write it as an average of ``f(x_i)/q(x_i)`` over samples ``x_i`` drawn from a density ``q``. This is the central result of this tutorial.

!!! info "The Monte Carlo estimator"
    Let ``F = \int f(x)\,dx`` be any integral, in one or in many dimensions, and let ``q`` be a density with ``q(x) > 0`` wherever ``f(x) \neq 0``. Draw ``x_1, \dots, x_N`` independently from ``q``.

    **(8) Monte Carlo estimator**
    ```math
    \textcolor{#EE7733}{\theta_N} = \frac{1}{N} \sum_{i=1}^{N} \frac{f(x_i)}{q(x_i)} .
    ```
    ```math
    E[\textcolor{#EE7733}{\theta_N}] = \textcolor{#4477AA}{F} .
    ```
     By the law of large numbers, ``\theta_N \to F`` as ``N \to \infty``.

    **(9) Variance of the estimator**
    ```math
    \mathrm{Var}[\textcolor{#EE7733}{\theta_N}] = \frac{\sigma_f^2}{N}, \qquad \sigma_f^2 = \mathrm{Var}_q\!\left[\frac{f(X)}{q(X)}\right], \qquad \text{standard deviation} = \frac{\sigma_f}{\sqrt{N}} .
    ```
    The variance is small when ``f/q`` is nearly constant, that is, when ``q`` follows the shape of ``f``.

    **Special cases.** Uniform samples on ``(a, b)`` give Method 2, formula (6). Uniform points in a box, with ``f`` the indicator of a region, give rule (1).

$(pseudo(["for i = 1, …, N", "    draw xᵢ from the density q", "    wᵢ ← f(xᵢ) / q(xᵢ)", "return θ = (w₁ + … + w_N) / N"]; title = "Monte Carlo estimator"))

Section 5 shows the variance (9) in experiments.
"""

# ╔═╡ 73cbdbc1-6363-56c4-8f75-b1ae28cf9db6
widget("repeat"; region = "koch", caption = md"**Figure 5.1.** The estimate (1) of the selected region, computed again and again with new random numbers, for ``N = 100``, ``1000`` and ``10\,000`` points. Each dot is one computation; dots with nearly equal values are stacked. The newest computation is red. Blue: the reference value.")

# ╔═╡ 4bda6301-6d36-5bfd-8ebc-a49761194dad
widget("spread"; example = "planck", caption = md"**Figure 5.3.** Left: the integrand ``f`` (blue; the shaded area is the integral) and the densities from which the samples are drawn, scaled by a common factor: grey without ``q`` (uniform), orange the selected ``q``. The ticks below the axis are the samples of the latest computation. Right: histograms of ``\theta_N`` over repeated computations with new random numbers, each from ``N`` samples. Blue: the exact value. Each histogram is scaled to the same height.")

# ╔═╡ f9eca7f7-145e-49e2-818e-12353fba3727
md"""
## 6. (Optional) Many dimensions

The estimator (8) and its variance (9) contain no reference to the dimension of the domain. A sample ``x_i`` may have one coordinate or one hundred; the code is the same, and the standard deviation ``\sigma_f/\sqrt{N}`` decreases with ``N`` at the same rate in every dimension. The dimension can enter only through ``\sigma_f``.

### 6.1 The volume of a ball in ``d`` dimensions

The unit ball in ``d`` dimensions is the set of points with ``x_1^2 + \dots + x_d^2 \le 1``. Its volume is known exactly, ``V_d = \pi^{d/2}/\Gamma(d/2 + 1)``: ``V_2 = \pi`` and ``V_3 = 4\pi/3``. This allows the Monte Carlo result to be checked. The ball lies in the cube ``[-1, 1]^d`` of volume ``2^d``, and rule (1) applies in every dimension with the same code.

$(pseudo(["N_inside ← 0", "for i = 1, …, N", "    draw x = (x₁, …, x_d), each coordinate uniform on (−1, 1)", "    if x₁² + … + x_d² ≤ 1:  N_inside ← N_inside + 1", "return 2ᵈ · N_inside / N"]; title = "Volume of the unit ball in d dimensions"))
"""

# ╔═╡ 3ee3dbda-34d6-410f-a96b-81dca95b71d7
widget("ball"; d = 3, caption = md"**Figure 6.1.** Left: the fraction ``p = V_d/2^d`` of the cube ``[-1, 1]^d`` that the unit ball occupies, for ``d = 1, \dots, 20`` (logarithmic axis); the selected dimension is red. Right: the estimate divided by the exact volume, after ``n`` points; the blue line marks the exact value.")

# ╔═╡ 0bf38c13-9853-54d5-96a8-350bedd70344
# Questions: multiple choice, numeric answers, questions with hidden answers and checks of code exercises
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
end;

# ╔═╡ 3edfabb2-b359-5dd9-9ee8-a640f139d135
numq(md"The box around the Koch snowflake has the area ``V = 1.08 \times 1.24 = 1.3392``. Of ``N = 6000`` points, 3100 lie inside. Compute the estimate of the area.", 1.3392 * 3100 / 6000; rtol = 0.001,
	why = md"By (1): ``1.3392 \cdot 3100/6000 = 0.692``.", head = "Question 2.1")

# ╔═╡ dc656f3f-49d6-40ec-86fe-34cf5647f7d0
written(md"Select the Koch snowflake and ``N = 1000``. Press **New random numbers** five times and write down the five final estimates. By how much do they differ? Repeat with ``N = 100\,000``.",
	md"With ``N = 1000`` the estimates typically differ in the second decimal (for example 0.68, 0.71, 0.70, 0.67, 0.69); with ``N = 100\,000`` they agree to about three decimals. The estimate is random, and its scatter decreases as ``N`` grows. But why is it so? (See section 5).";
	head = "Task 2.2")

# ╔═╡ 8d4f45a0-1e87-5826-aaf5-de33d2552653
mcq(md"The law of large numbers requires independent samples. In which case does the estimate (1) **not** converge to the size of the region?",
	md"Each run uses a different seed." => md"Different seeds give independent sequences; each run converges.",
	md"The random number generator repeats its sequence after 1000 numbers, so that ``x_{1001}, x_{1002}, \dots`` equal ``x_1, x_2, \dots``." => md"The samples are then not independent. Every block repeats the first 1000 points, and the estimate keeps the value obtained from 1000 points. Generators in practical use have periods far longer than any simulation.",
	md"The region has a boundary of infinite length." => md"The boundary enters only through the inside test; the indicator ``X_i`` has the finite mean ``F/V``.";
	correct = 2, head = "Question 3.2")

# ╔═╡ d1121d0f-3dab-5d10-8a07-3dfdc914a888
numq(md"The integral ``\int_0^4 f(x)\,dx`` is estimated from five uniform samples with ``f(x_i) = 1.2,\ 0.4,\ 2.0,\ 0.8,\ 1.1``. Compute the estimate.", 4.4; rtol = 0.001,
	why = md"``\langle f \rangle = 5.5/5 = 1.1`` and ``b - a = 4``; by (6), ``4 \cdot 1.1 = 4.4``.", head = "Question 4.1")

# ╔═╡ 63945ad8-7bd6-5073-be37-5ac2962a901e
mcq(md"Play method 1 and 2 of Figure 4.1 several times. Which estimate scatters less, and why?",
	md"Method 1, because it uses two random numbers per sample." => md"More random numbers per sample add randomness; they do not remove it.",
	md"Method 2. Each sample contributes the exact height ``f(x_i)`` instead of an outcome 1 or 0 that depends on the random height ``y_i``." => md"Method 2 replaces each outcome by its probability. The mean is unchanged, and the variance decreases.",
	md"Both scatter equally." => md"Compare the right panels of both methods.";
	correct = 2, head = "Question 4.2")

# ╔═╡ ffc70bae-45ee-5ef1-9f62-a6a611bc4407
written(md"Select ``q(x) = x^3 e^{-x}/6`` in Method 3 of Figure 4.1. Compare the orange estimate with the grey one: which settles faster? Then compare the dashed green curve of ``q`` with the curve of ``f``. Where does ``q`` place its samples, and does it cover every part of the interval where ``f`` is non-zero?",
	md"The orange estimate settles much faster than the grey one. The density ``q`` has nearly the same shape as ``f``: it is large where ``f`` is large, near the peak at ``x \approx 3``, and small where ``f`` is small. Most samples therefore fall where they matter most, and few are wasted on the region ``x > 10``. Because ``q`` follows ``f``, every sample contributes nearly the same value ``f(x_i)/q(x_i)``, and an average of nearly equal numbers fluctuates little. In addition, ``q`` is positive on the whole interval, so no part of the integral is missed. A good density **matches the shape of ``f``** and **covers its whole support**.";
	head = "Task 4.3")

# ╔═╡ f198dbdc-7724-47b5-b9ef-f471c0f6c200
written(md"Select ``q`` uniform on ``[0, 5]``. Where does the estimate settle? Does it approach ``F`` if more samples are used? Which condition in (7) is violated?",
	md"The estimate settles near 4.90, not at ``F = 6.49``, and more samples do not change this. The density is zero on ``(5, 15]``, where ``f`` is not zero; this part of the interval is never sampled, and its contribution is missing. The estimator converges to ``\int_0^5 f(x)\,dx = 4.90``: it is **biased**. The condition ``q(x) > 0`` wherever ``f(x) \neq 0`` is violated. ";
	head = "Task 4.4")

# ╔═╡ e8c9dd00-c9b2-4c41-bac9-6bfe68b48751
written(md"Select the normal density with mean 2.8 and standard deviation 1. Play the figure several times and describe the orange curve. At ``x = 9``, ``f(9) = 0.090`` and ``q(9) = 1.9 \times 10^{-9}``. What does a sample at ``x = 9`` contribute, and why does this explain the curve?",
	md"The orange curve is mostly smooth but sometimes jumps suddenly, and different runs end at quite different values. A sample at ``x = 9`` contributes ``f/q \approx 0.090/(1.9 \times 10^{-9}) \approx 5 \times 10^{7}``. Such samples are rare, because ``q`` is tiny there, but when one occurs it dominates the average. The normal density decays faster than ``f`` for large ``x``; a density ``q`` must not be much smaller than ``|f|`` anywhere. The estimator is unbiased, but its variance is very large.";
	head = "Task 4.5")

# ╔═╡ f446a9f6-ea3e-41a2-af2e-b134d8dbb770
mcq(md"Which of the four densities in step 3 is a good choice for this integral?",
	md"``q(x) = x^3 e^{-x}/6``" => md"It has nearly the shape of ``f``, so ``f/q`` is nearly constant and the estimate fluctuates little.",
	md"``q(x) = e^{-x}``" => md"It places most samples near 0, where ``f`` is small, and few at large ``x``, where the ratio ``f/q = x^3/(1 - e^{-x})`` becomes large.",
	md"The normal density with mean 2.8 and standard deviation 1" => md"Its tails are too thin: rare samples at large ``x`` receive huge weights.",
	md"The uniform density on ``[0, 5]``" => md"It never samples ``(5, 15]``; the estimator is biased.";
	correct = 1, head = "Question 4.6")

# ╔═╡ 88044a13-7970-50aa-9a19-2a369fe82019
mcq(md"Play Figure 5.1 until about fifty computations have been made. By what factor does the spread of the results decrease from ``N = 100`` to ``N = 10\,000``?",
	md"About 100" => md"Compare the standard deviations below the figure.",
	md"About 10" => md"One hundred times more points reduce the spread tenfold. See section 5.1.",
	md"It does not decrease." => md"Compare the rows of the figure.";
	correct = 2, head = "Question 5.1")

# ╔═╡ ebc8a4ae-4930-5e69-a670-0014a1dcea6b
numq(md"An estimate with ``N = 10\,000`` samples has the standard deviation 0.03. How many samples give the standard deviation 0.003?", 1e6; rtol = 0.001,
	why = md"The standard deviation must decrease tenfold, which requires ``10^2 = 100`` times as many samples: ``N = 10^6``.", head = "Question 5.3")

# ╔═╡ 68d1e501-583e-56ca-b56a-78c2e749421d
mcq(md"Select ``\int_0^1 x^3\,dx`` and the density ``q(x) = 4x^3``. The orange histogram collapses to a single bar at ``1/4``. Why?",
	md"``q`` is proportional to ``f``, so every ratio ``f(x_i)/q(x_i) = x_i^3/(4x_i^3) = 1/4`` equals the integral." => md"The variance is zero. In general the proportional density ``q = f/F`` requires the unknown ``F``; here ``F`` is known, which makes the example artificial but instructive.",
	md"The number of samples is large." => md"The bar appears for every ``N``, even ``N = 1``.",
	md"The random number generator repeats itself." => md"The samples are different; only their ratios are equal.";
	correct = 1, head = "Question 5.4")

# ╔═╡ a961fc2c-61fa-45f5-8f3b-6a6e8ff02d0c
written(md"Select the integral of Section 4 and each of its four densities in turn. Rank them by the width of the orange histogram, and relate the ranking to the shape of the dashed orange curve in the left panel.",
	md"Narrowest: ``q(x) = x^3 e^{-x}/6``, whose curve has nearly the shape of ``f``. Next, the uniform density on ``[0, 5]``: its histogram is also narrow, but it is centred at 4.90, far from the exact value, because ``q`` is zero on ``(5, 15]``. The exponential and the normal density give wider histograms than uniform sampling: the exponential puts too few samples at large ``x``, and the normal density has too thin tails, so its histogram has a long tail to the right. A narrow histogram is useful only if it is centred at ``F``.";
	head = "Task 5.5")

# ╔═╡ 2918ea05-ea1c-4825-95d6-9ce2e79e2a25
written(md"Set ``N = 100\,000`` and increase ``d`` from 2 to 20, playing the figure at each step. Describe the estimate. From which dimension on does it fail, and how does the left panel explain this?",
	md"For small ``d`` the estimate is close to the exact value. As ``d`` grows, the fraction ``p`` falls rapidly (``d = 10``: ``p = 0.0025``; ``d = 15``: ``p = 1.2 \times 10^{-5}``), so fewer and fewer points land inside. Around ``d = 15`` only one or two of the ``10^5`` points fall inside, and the estimate jumps between 0 and a large value. From ``d \approx 16`` on, the bar lies below the line ``1/N``; usually no point falls inside, and the estimate is 0.";
	head = "Task 6.2")

# ╔═╡ 43a4fa42-d1a0-4c3e-8374-e652de35d2ee
mcq(md"Which statement explains the failure for large ``d``?",
	md"Monte Carlo integration does not work in high dimensions." => md"The method and its error formula are the same in every dimension. The failure comes from this particular choice of samples.",
	md"The terms ``W_i`` are ``2^d`` or 0, and ``2^d`` is obtained only with the tiny probability ``p``. The ratio ``\sigma_f/F`` grows like ``1/\sqrt{p}``, so far more samples are needed." => md"The uniform density on the cube is a poor density ``q`` for this integrand: almost all samples fall where ``f = 0``. As in Section 4.1, the cure is a density concentrated where ``f`` is non-zero.",
	md"The random numbers are not independent in high dimensions." => md"The coordinates are drawn independently in every dimension.";
	correct = 2, head = "Question 6.4")

# ╔═╡ 8e2351bd-0857-5c24-b618-58fca3cc5b50
written(md"Which theorem guarantees that a Monte Carlo estimator converges as ``N \to \infty``? State its assumptions.",
	md"The law of large numbers. It assumes independent random variables with the same distribution and a finite mean ``\mu``. Under these assumptions the sample mean converges to ``\mu``."; head = "Practice question 1")

# ╔═╡ c9482daf-36a6-507a-9476-a6fb91b42856
written(md"Two runs of the same Monte Carlo program give different results. Explain why. How can the accuracy of a result be judged?",
	md"The estimate is a function of random samples and therefore a random variable; different random numbers give different values. The same result is obtained only with the same sequence of random numbers. The accuracy is described by the standard deviation ``\sigma_f/\sqrt{N}`` of the estimate, formula (9); in practice, ``\sigma_f`` is estimated from the same samples."; head = "Practice question 2")

# ╔═╡ 58da44d2-ec4e-57a7-aad4-ec9cbe334242
written(md"Write ``F = \int_a^b f(x)\,dx`` as an expectation with respect to a uniform random variable, state the Monte Carlo estimator ``\theta_N``, and explain the factor ``b - a``.",
	md"``F = \int_a^b f(x)\,\frac{b - a}{b - a}\,dx = (b - a)\,E[f(X)]`` with ``X \sim \mathcal{U}(a, b)``, whose density is ``1/(b - a)``. Estimator: ``\theta_N = \frac{b - a}{N}\sum_{i=1}^N f(x_i)`` with independent ``x_i \sim \mathcal{U}(a, b)``. The factor ``b - a`` is the reciprocal of the uniform density; the expectation is the average height of ``f``, and the integral is width times average height."; head = "Practice question 3")

# ╔═╡ 763e8d8d-0c01-5bdd-9d6d-f2485d8bb579
numq(md"Compute analytically the variance of the Monte Carlo estimator of ``\int_0^1 x^3\,dx`` with ``N`` samples from ``\mathcal{U}(0, 1)``. Enter ``N \cdot \mathrm{Var}[\theta_N]``.", 9 / 112; rtol = 0.01,
	why = md"``\mathrm{Var}[\theta_N] = \frac1N \mathrm{Var}[X^3] = \frac1N\big(E[X^6] - E[X^3]^2\big) = \frac1N\big(\tfrac17 - \tfrac1{16}\big) = \frac{9}{112\,N} \approx \frac{0.0804}{N}``.", head = "Practice question 4")

# ╔═╡ 40a262f1-7b89-5762-9276-ee27d3495981
numq(md"Compute analytically the variance of the importance sampling estimator of ``\int_0^1 x^3\,dx`` with the density ``q(x) = 2x`` on ``[0, 1]``. Enter ``N \cdot \mathrm{Var}[\theta_N]``.", 1 / 48; rtol = 0.01,
	why = md"The ratios are ``f/q = x^3/(2x) = x^2/2``. ``E_q[X^2/2] = \int_0^1 \tfrac{x^2}{2}\,2x\,dx = \tfrac14`` (the integral) and ``E_q[X^4/4] = \int_0^1 \tfrac{x^4}{4}\,2x\,dx = \tfrac1{12}``. Hence ``\mathrm{Var}[\theta_N] = \frac1N\big(\tfrac1{12} - \tfrac1{16}\big) = \frac{1}{48\,N} \approx \frac{0.0208}{N}``, about four times less than with uniform samples. Compare with Figure 5.3.", head = "Practice question 5")

# ╔═╡ dcbb81fb-2171-5b81-b3fd-c7f9cfa05084
numq(md"Repeat Practice question 5 with the density ``q(x) = 3x^2``. Enter ``N \cdot \mathrm{Var}[\theta_N]``.", 1 / 240; rtol = 0.01,
	why = md"Ratios ``x^3/(3x^2) = x/3``. ``E_q[X^2/9] = \int_0^1 \tfrac{x^2}{9}\,3x^2\,dx = \tfrac1{15}``, so ``\mathrm{Var}[\theta_N] = \frac1N\big(\tfrac1{15} - \tfrac1{16}\big) = \frac{1}{240\,N}``. The closer ``q`` follows the shape of ``x^3``, the smaller the variance.", head = "Practice question 6")

# ╔═╡ 51da200e-90ea-514f-96f3-d6f56f637fa6
numq(md"The integral ``\int_0^2 x\,dx`` is estimated with ``N = 100`` uniform samples. Compute ``\mathrm{Var}[\theta_N]``. (For ``X \sim \mathcal{U}(0, 2)``: ``\mathrm{Var}[X] = 1/3``.)", 4 / 300; rtol = 0.01,
	why = md"``(b - a)^2\,\mathrm{Var}[f(X)]/N = 4 \cdot \tfrac13/100 \approx 0.0133``.", head = "Practice question 7")

# ╔═╡ a97982ac-d671-55a4-addd-b30e0ac92869
written(md"How does the standard deviation of a Monte Carlo estimator depend on ``N``? How many more samples are needed to reduce it tenfold?",
	md"It is ``\sigma_f/\sqrt{N}``, because the variance of the mean of ``N`` independent terms is ``\sigma_f^2/N``. A tenfold reduction requires ``10^2 = 100`` times as many samples."; head = "Practice question 8")

# ╔═╡ c1018e1c-a526-52f9-a47b-85876b168b1d
written(md"Write pseudocode that estimates ``\int_\Omega f(x)\,d^dx`` over a box ``\Omega`` of volume ``V`` from ``N`` uniform samples.",
	md"""
	```
	for i = 1, …, N
	    draw xᵢ uniformly in Ω
	    wᵢ ← V · f(xᵢ)
	return θ = (w₁ + … + w_N) / N
	```"""; head = "Practice question 9")

# ╔═╡ 953e8156-465b-5a44-b160-ca8a2fc211a5
written(md"Write pseudocode for the importance sampling estimator of ``E_p[h(X)]`` with a density ``q``.",
	md"""
	```
	for i = 1, …, N
	    draw xᵢ from q
	    wᵢ ← h(xᵢ) · p(xᵢ) / q(xᵢ)
	return (w₁ + … + w_N) / N
	```"""; head = "Practice question 10")

# ╔═╡ ce990074-5623-56e8-8d28-4faf8e4e5bcc
written(md"Which condition must the density ``q`` satisfy in importance sampling, and what happens if it is violated?",
	md"``q(x) > 0`` wherever ``f(x) \neq 0``. If ``q`` vanishes on a part of the domain where ``f`` does not, that part is never sampled and its contribution is missing. The estimator is then biased and converges to a wrong value."; head = "Practice question 11")

# ╔═╡ 49dd0986-6aaf-5417-a8c1-ed4588e2c252
written(md"Explain why importance sampling can increase the variance compared with uniform sampling, and give an example.",
	md"The variance is ``\mathrm{Var}_q[f/q]/N``. If ``q`` is much smaller than ``|f|`` in some region, samples there are rare but receive very large ratios ``f/q``, which dominate the average. Example: for ``f(x) = x^3/(e^x - 1)``, a normal density with mean 2.8 and standard deviation 1 decays faster than ``f`` for large ``x`` (Figures 4.1 and 5.3)."; head = "Practice question 12")

# ╔═╡ 23fe1871-9f5e-50a9-9acb-c1876cc62572
written(md"A Monte Carlo result can differ from the exact value for two different reasons. Name both and state which of them decreases as ``N`` grows.",
	md"(1) The random error, caused by the finite number of samples; it decreases as ``1/\sqrt{N}`` by (9). (2) A systematic error, for example from a density ``q`` that vanishes where ``f`` does not, from an inexact inside test, or from dependent samples. It does not decrease with ``N`` and the scatter of the estimates does not reveal it."; head = "Practice question 13")

# ╔═╡ 1cda5c3f-4511-589e-a4ea-27f32a05d57d
# Figure 5.2: the regions of Figure 2.1 in Julia, and the standard deviation of the estimate (1) against N
begin
	# Each notebook session draws its own seed, so that different notebooks use different random numbers.
	const SEED0 = rand(RandomDevice(), 1000:9999)
	rng_of(k, seed) = Xoshiro(10_000 * SEED0 + 100k + seed)

	# Koch snowflake: the triangle with side 1, refined L times; the inside test uses a raster of the polygon
	function koch(L)
		P = [(0.0, 0.0), (0.5, sqrt(3) / 2), (1.0, 0.0)]
		for _ in 1:L
			P = reduce(vcat, map(zip(P, circshift(P, -1))) do (p, q)
				v = (q .- p) ./ 3; a = p .+ v
				[p, a, a .+ (v[1] / 2 - sqrt(3) / 2 * v[2], sqrt(3) / 2 * v[1] + v[2] / 2), a .+ v]
			end)
		end
		P
	end
	function raster(P, (x0, x1), (y0, y1), R)   # scanline fill: M[i, j] is true if pixel (i, j) lies inside the polygon
		M = falses(R, R); E = collect(zip(P, circshift(P, -1)))
		for j in 1:R
			y = y0 + (j - 0.5) * (y1 - y0) / R
			xs = sort!([p[1] + (y - p[2]) * (q[1] - p[1]) / (q[2] - p[2]) for (p, q) in E if (p[2] <= y) != (q[2] <= y)])
			for k in 1:2:length(xs)-1
				M[clamp(ceil(Int, (xs[k] - x0) / (x1 - x0) * R + 0.5), 1, R):clamp(floor(Int, (xs[k+1] - x0) / (x1 - x0) * R + 0.5), 1, R), j] .= true
			end
		end
		M
	end
	const KOCH = koch(7)
	const KOCH_BOX = ((-0.04, 1.04), (-0.33, 0.91))
	const KOCH_MASK = raster(KOCH, KOCH_BOX..., 2048)
	in_koch(p) = (i = floor(Int, (p[1] + 0.04) / 1.08 * 2048) + 1; j = floor(Int, (p[2] + 0.33) / 1.24 * 2048) + 1; 1 <= i <= 2048 && 1 <= j <= 2048 && KOCH_MASK[i, j])
	function in_mandelbrot(cx, cy)
		x = y = 0.0
		for _ in 1:500
			x, y = x * x - y * y + cx, 2x * y + cy
			x * x + y * y > 4 && return false
		end
		true
	end

	# a region: dimension, box, inside test, and the exact or reference size F
	const SHAPES = [
		"Koch snowflake (2D)" => (d = 2, box = KOCH_BOX, inside = in_koch,   # F: shoelace area of the polygon
			F = abs(sum(p[1] * q[2] - q[1] * p[2] for (p, q) in zip(KOCH, circshift(KOCH, -1)))) / 2),
		"Mandelbrot set (2D)" => (d = 2, box = ((-2.0, 0.5), (-1.15, 1.15)), inside = p -> in_mandelbrot(p...), F = 1.5136),
		"Steinmetz solid: two crossing cylinders (3D)" => (d = 3, box = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)), inside = p -> p[1]^2 + p[2]^2 <= 1 && p[1]^2 + p[3]^2 <= 1, F = 16 / 3),
		"torus (3D)" => (d = 3, box = ((-1.4, 1.4), (-1.4, 1.4), (-0.4, 0.4)), inside = p -> (hypot(p[1], p[2]) - 1)^2 + p[3]^2 <= 0.16, F = 2π^2 * 0.16),
		"quarter disc (2D)" => (d = 2, box = ((0.0, 1.0), (0.0, 1.0)), inside = p -> p[1]^2 + p[2]^2 <= 1, F = π / 4),
		"unit ball (3D)" => (d = 3, box = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)), inside = p -> sum(abs2, p) <= 1, F = 4π / 3)]
	boxvol(S) = prod(b - a for (a, b) in S.box)
	se(S, N) = (p = S.F / boxvol(S); boxvol(S) * sqrt(p * (1 - p) / N))
	estimate(S, N, rng) = boxvol(S) * count(_ -> S.inside(ntuple(i -> S.box[i][1] + (S.box[i][2] - S.box[i][1]) * rand(rng), S.d)), 1:N) / N

	function fig_rate(name, seed; K = 40, Ns = [100, 300, 1000, 3000, 10_000, 30_000])
		S = last(SHAPES[findfirst(==(name), first.(SHAPES))])
		sd = [std([estimate(S, N, rng_of(60 + k + 50j, seed)) for k in 1:K]) for (j, N) in enumerate(Ns)]
		f = fig(w = 680, h = 290, xr = (70, 45_000), yr = (se(S, 45_000) / 2, se(S, 70) * 2), xlog = true, ylog = true, xlabel = "number of points N", ylabel = "standard deviation of θ_N")
		line!(f, [70, 45_000], se.(Ref(S), [70, 45_000]); c = COL.blue, w = 2); dots!(f, Ns, sd; c = COL.orange, r = 4.5)
		a, b = 300, 3000   # a slope triangle: N × 10 divides the standard deviation by √10
		seg!(f, a, se(S, a), b, se(S, a)); seg!(f, b, se(S, a), b, se(S, b))
		text!(f, sqrt(a * b), se(S, a), "N × 10"; anchor = "middle", dy = -9, size = 11.5, c = "#555")
		text!(f, b, sqrt(se(S, a) * se(S, b)), " standard deviation ÷ √10"; size = 11.5, c = "#555")
		legend!(f, [("formula (9)", COL.blue), ("measured from $(K) runs", COL.orange, :dot)])
		figure(f; caption = Markdown.parse("**Figure 5.2.** The standard deviation of the estimate (1) of the selected region as a function of ``N``, on logarithmic axes. Orange: measured from $(K) runs for each ``N``. Blue: formula (9). The slope of the line is ``-1/2``."))
	end
end;

# ╔═╡ 861d5034-a416-552c-8339-c4cfc281c32b
md"""
### 5.1 The variance of ``\theta_N``

The spread in Figure 5.1 is measured by the variance of ``\theta_N``. The estimator (8) is ``1/N`` times a sum of ``N`` independent terms ``W_i = f(X_i)/q(X_i)`` with the same distribution. With the rules of the refresher box,

```math
\mathrm{Var}[\textcolor{#EE7733}{\theta_N}]
= \mathrm{Var}\!\left[\frac{1}{N} \sum_{i=1}^{N} W_i\right]
\;\overset{\text{constant}}{=}\; \frac{1}{N^2}\, \mathrm{Var}\!\left[\sum_{i=1}^{N} W_i\right]
\;\overset{\text{independent}}{=}\; \frac{1}{N^2}\, N\,\mathrm{Var}[W] = \frac{\mathrm{Var}[W]}{N},
```

which is formula (9). For uniform samples on ``(a, b)``, ``W = (b - a) f(X)`` and ``\mathrm{Var}[\theta_N] = (b - a)^2\,\mathrm{Var}[f(X)]/N``. 

Two quantities determine the error:

- the number of samples, through ``1/\sqrt{N}``: halving the error requires four times as many samples, and each additional correct digit requires one hundred times as many;
- the variation of the terms ``W = f/q``, through ``\sigma_f``: the more nearly constant ``f/q`` is, the smaller the error.

Figure 5.2 compares the standard deviation ``\sigma_f/\sqrt{N}`` with the spread measured from repeated computations.

Region $(@bind s5_shape Select(first.(SHAPES))) ``\qquad`` $(@bind s5_seed Seed(0; label = "New runs"))
"""

# ╔═╡ f5fb460d-3e1c-5cb3-ac85-fb7b8ecfd2c3
fig_rate(s5_shape, s5_seed)

# ╔═╡ ac8e6b74-e2e8-5467-b0c2-dc591004f572
# Section 6: the number of evaluations a grid and random points need for 1 % accuracy, in d dimensions
begin
	# test integrand exp(−|x|²) on [0, 1]^d; it is a product, so the exact value and the grid estimate factorise
	const I1 = 0.7468241328124270          # ∫₀¹ exp(−x²) dx
	const M2 = 0.5981440066613235          # ∫₀¹ exp(−2x²) dx
	grid_avg(n) = sum(exp(-((i - 0.5) / n)^2) for i in 1:n) / n          # average of exp(−x²) over n evenly spaced values
	# grid: n^d evaluations, with the fewest values per axis n whose relative error is at most tol
	grid_cost(d; tol = 0.01) = (n = 1; while abs((grid_avg(n) / I1)^d - 1) > tol; n += 1; end; float(n)^d)
	# random points: N such that the standard deviation of θ_N is tol times the exact value
	mc_cost(d; tol = 0.01) = ((M2 / I1^2)^d - 1) / tol^2

	function fig_cost()
		ds = 1:20; g = grid_cost.(ds); m = mc_cost.(ds)
		f = fig(w = 640, h = 330, xr = (0.5, 20.5), yr = (1, 1e21), ylog = true, xlabel = "dimension d", ylabel = "evaluations of f",
			xticks = [1, 5, 10, 15, 20], yticks = [1, 1e5, 1e10, 1e15, 1e20], yticklabels = ["1", "10⁵", "10¹⁰", "10¹⁵", "10²⁰"])
		for (v, s) in [(1e9, "1 second"), (3.15e16, "1 year")]
			seg!(f, 0.5, v, 20.5, v; c = "#999", w = 1, dash = "4 3"); text!(f, 0.8, v, s; dy = -8, size = 11, c = "#777", bg = true)
		end
		line!(f, ds, g; c = COL.blue, w = 2.2); dots!(f, ds, g; c = COL.blue, r = 3.4)
		line!(f, ds, m; c = COL.orange, w = 2.2); dots!(f, ds, m; c = COL.orange, r = 3.4)
		legend!(f, [("grid of evenly spaced points", COL.blue), ("random points (Monte Carlo)", COL.orange)]; at = :tl)
		figure(f; caption = md"**Figure 6.2.** Number of evaluations of ``f`` needed to compute ``\int_{[0,1]^d} e^{-|x|^2}\,dx`` with a relative error of 1 %, as a function of the dimension ``d`` (logarithmic axis). Blue: a grid with the smallest number of points per axis that reaches this accuracy. Orange: random points, with ``N`` chosen so that the standard deviation of ``\theta_N`` is 1 % of the exact value. Dashed lines: the number of evaluations a computer performs in one second and in one year, at ``10^9`` evaluations per second.")
	end
end;

# ╔═╡ af0e4fe5-a2df-48e2-9665-4038412c9d63
fig_cost()

# ╔═╡ 49940b39-3989-56c6-851b-6ee6578ed7e0
# Exercises: checks of the programming exercises
begin
	function check_volume(volume)
		r = tryrun(() -> (volume(p -> sum(abs2, p) <= 1, 3, 200_000, Xoshiro(1)), volume(p -> (hypot(p[1], p[2]) - 1)^2 + p[3]^2 <= 0.16, 3, 200_000, Xoshiro(2))))
		r isa Tuple && all(x -> x isa Real, r) || return check(r, false, md"", md"The function must return one number.")
		ok = abs(r[1] - 4π / 3) < 0.04 && abs(r[2] - 2π^2 * 0.16) < 0.04
		check(r, ok, Markdown.parse("Ball: $(fmt(r[1]; d = 4)) (exact 4.189). Torus: $(fmt(r[2]; d = 4)) (exact 3.158)."),
			Markdown.parse("The function returns $(fmt(r[1]; d = 4)) for the unit ball (exact 4.189) and $(fmt(r[2]; d = 4)) for the torus (exact 3.158)."),
			hint = md"A uniform point in ``[-1.5, 1.5]^d`` is `1.5 .* (2 .* rand(rng, d) .- 1)`. By (1), the estimate is the volume of the cube, ``3^d``, times the fraction of points inside.")
	end

	function check_integrate(mc_integrate)
		r = tryrun(() -> (mc_integrate(x -> exp(-x^2), 0, 2, 100_000, Xoshiro(3)), mc_integrate(x -> x^2, 0, 1, 100_000, Xoshiro(4))))
		r isa Tuple && all(x -> x isa Real, r) || return check(r isa ErrorException || r === missing ? r : 0, false, md"", md"The function must return one number.")
		θ1, θ2 = r; ok = abs(θ1 - 0.88208) < 0.01 && abs(θ2 - 1 / 3) < 0.005
		check(r, ok, Markdown.parse("Both estimates are correct: $(fmt(θ1; d = 4)) (exact 0.8821) and $(fmt(θ2; d = 4)) (exact 0.3333)."),
			Markdown.parse("For ``\\int_0^2 e^{-x^2}dx``: estimate $(fmt(θ1; d = 4)), exact 0.8821. For ``\\int_0^1 x^2 dx``: estimate $(fmt(θ2; d = 4)), exact 0.3333."),
			hint = md"Evaluate `f` at ``N`` uniform points on ``(a, b)``; the estimate is ``(b - a)`` times the average of these values.")
	end

	# the integrand and the proposal of Section 4 (Figure 4.1, step 3)
	f_planck(x) = x^3 / expm1(x)
	q_gamma(x) = x^3 * exp(-x) / 6
	const PLANCK15 = let h = 15 / 20_000
		h / 3 * sum((i == 20_000 ? 1 : isodd(i) ? 4 : 2) * f_planck(i * h) for i in 1:20_000)   # Simpson's rule; f(0) = 0
	end

	function check_importance(is_planck)
		r = tryrun(() -> [is_planck(1000, Xoshiro(s)) for s in 1:300])
		r isa Vector && all(x -> x isa Real, r) || return check(r isa ErrorException || r === missing ? r : 0, false, md"", md"The function must return one number.")
		m, s = mean(r), std(r); ok = abs(m - PLANCK15) < 0.01 && s < 0.08
		check(r, ok, Markdown.parse("Over 300 runs with ``N = 1000``: mean $(fmt(m; d = 4)) (exact $(fmt(PLANCK15; d = 5))), standard deviation $(fmt(s; d = 2)). Uniform samples on ``[0, 15]`` give a standard deviation of about 0.2."),
			abs(m - PLANCK15) >= 0.01 ? Markdown.parse("Over 300 runs the mean of the estimates is $(fmt(m; d = 4)), but ``F = $(fmt(PLANCK15; d = 5))``. The estimator is biased.") :
				Markdown.parse("The mean is correct, but the standard deviation over 300 runs is $(fmt(s; d = 2)); with this proposal it should be below 0.08."),
			hint = md"Each sample contributes ``f(x_i)/q(x_i)`` if ``x_i \in [0, 15]`` and 0 otherwise. The density of the proposal is `q_gamma(x)`.")
	end
end;

# ╔═╡ 0d999e2e-6793-56b3-bf75-690a2365f141
check_volume(volume)

# ╔═╡ 600376ab-26a7-551e-9b41-ccbd35878d8b
check_integrate(mc_integrate)

# ╔═╡ a43b92dc-10d5-55e6-966d-901dbb4a340b
function is_planck(N, rng)
	x = randexp(rng, N) .+ randexp(rng, N) .+ randexp(rng, N) .+ randexp(rng, N)   # samples from q
	return mean(f_planck.(x) .* (x .<= 15))
end

# ╔═╡ 0d3bd27f-35a8-5f8d-9382-5d71694a2a1d
check_importance(is_planck)

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
Markdown = "d6f4376e-aef5-505a-96c1-9c027394607a"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[compat]
PlutoUI = "~0.7.83"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.13.4"
manifest_format = "2.1"
project_hash = "0940fafda02cac28db5d8ec327bde1ff3e76ad6b"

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
git-tree-sha1 = "61761f58648aa7217445f24f841839b78c712232"
registries = "General"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.12.3"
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
git-tree-sha1 = "e189d0623e7ce9c37389bac17e80aac3b0302e75"
registries = "General"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.83"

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
git-tree-sha1 = "908fec9df6c5de98548ead82a468c95ccf6cd263"
registries = "General"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.7.0"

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
# ╟─eab1c160-5d31-531f-b8f8-8d5a63e7f229
# ╟─1bee27fd-ffd8-5bfe-810b-027053673c2a
# ╟─c4cd077f-addf-5a3a-a069-ed4164877861
# ╟─8746bf88-86e6-59ab-b2d8-2b37cc31e2d1
# ╟─914e8d27-fdbd-55dd-8c6c-691e0c7c374f
# ╟─54bbf553-aa95-585d-8596-0a7ae075cec3
# ╟─7360eddf-93e2-5585-b0d6-899f01fa2622
# ╟─147c75b8-e586-5bbf-a052-b2f8e1353a4d
# ╟─3edfabb2-b359-5dd9-9ee8-a640f139d135
# ╟─dc656f3f-49d6-40ec-86fe-34cf5647f7d0
# ╟─9fdced0c-3edf-51bc-a84b-a69665229e68
# ╟─dddd9d65-0556-5dfa-8f37-ed9dc01b63bb
# ╟─8d4f45a0-1e87-5826-aaf5-de33d2552653
# ╟─54a82fec-9a61-50e2-9134-c15aa6d26ac7
# ╟─d4a6bc2a-8306-52c7-a4f1-a2d60e89cc07
# ╟─d1121d0f-3dab-5d10-8a07-3dfdc914a888
# ╟─63945ad8-7bd6-5073-be37-5ac2962a901e
# ╟─71bde1e6-ebff-5ecc-ba5a-09c8d6fb32bf
# ╟─ffc70bae-45ee-5ef1-9f62-a6a611bc4407
# ╟─f198dbdc-7724-47b5-b9ef-f471c0f6c200
# ╟─e8c9dd00-c9b2-4c41-bac9-6bfe68b48751
# ╟─f446a9f6-ea3e-41a2-af2e-b134d8dbb770
# ╟─d2f64e99-a55e-4b5c-a0e5-54dd0b3a815e
# ╟─52c979d4-d598-51f1-b675-8786ae02976a
# ╟─73cbdbc1-6363-56c4-8f75-b1ae28cf9db6
# ╟─88044a13-7970-50aa-9a19-2a369fe82019
# ╟─861d5034-a416-552c-8339-c4cfc281c32b
# ╟─f5fb460d-3e1c-5cb3-ac85-fb7b8ecfd2c3
# ╟─ebc8a4ae-4930-5e69-a670-0014a1dcea6b
# ╟─d86a8f78-250b-599e-b969-23fdbf0a376b
# ╟─4bda6301-6d36-5bfd-8ebc-a49761194dad
# ╟─68d1e501-583e-56ca-b56a-78c2e749421d
# ╟─a961fc2c-61fa-45f5-8f3b-6a6e8ff02d0c
# ╟─f9eca7f7-145e-49e2-818e-12353fba3727
# ╟─3ee3dbda-34d6-410f-a96b-81dca95b71d7
# ╟─2918ea05-ea1c-4825-95d6-9ce2e79e2a25
# ╟─43a4fa42-d1a0-4c3e-8374-e652de35d2ee
# ╟─4e2e5546-c695-4710-86f5-da73737d2e75
# ╟─af0e4fe5-a2df-48e2-9665-4038412c9d63
# ╟─3f3b70c6-53aa-522f-8a26-93f25114764a
# ╟─116996ea-7c8e-5119-b707-775db4c783a3
# ╟─8e2351bd-0857-5c24-b618-58fca3cc5b50
# ╟─c9482daf-36a6-507a-9476-a6fb91b42856
# ╟─58da44d2-ec4e-57a7-aad4-ec9cbe334242
# ╟─763e8d8d-0c01-5bdd-9d6d-f2485d8bb579
# ╟─40a262f1-7b89-5762-9276-ee27d3495981
# ╟─dcbb81fb-2171-5b81-b3fd-c7f9cfa05084
# ╟─51da200e-90ea-514f-96f3-d6f56f637fa6
# ╟─a97982ac-d671-55a4-addd-b30e0ac92869
# ╟─c1018e1c-a526-52f9-a47b-85876b168b1d
# ╟─953e8156-465b-5a44-b160-ca8a2fc211a5
# ╟─ce990074-5623-56e8-8d28-4faf8e4e5bcc
# ╟─49dd0986-6aaf-5417-a8c1-ed4588e2c252
# ╟─23fe1871-9f5e-50a9-9acb-c1876cc62572
# ╟─8dc259a1-a819-52f7-9997-9f1d47fe96a6
# ╠═140f638d-831d-535b-9ac9-4147a41e63f1
# ╟─0d999e2e-6793-56b3-bf75-690a2365f141
# ╟─e0a2f327-1114-5459-91fa-2f90fe05e11a
# ╠═299462b7-fb44-58b4-a4a8-9497d34873b5
# ╟─600376ab-26a7-551e-9b41-ccbd35878d8b
# ╟─a837caa2-be3f-5e67-ab27-499d948c9821
# ╠═a43b92dc-10d5-55e6-966d-901dbb4a340b
# ╟─0d3bd27f-35a8-5f8d-9382-5d71694a2a1d
# ╟─0eaab4a4-855b-5f79-b32b-bbef374983ea
# ╟─9adc270d-81df-5998-8945-ee6da095792f
# ╟─6603569a-7c85-5efe-884e-947b9f7f085c
# ╟─4aa99482-2be3-5b43-b679-abd68b95a4ec
# ╟─2d77a988-f115-5b4f-8439-5ac272cd6ae7
# ╟─0bf38c13-9853-54d5-96a8-350bedd70344
# ╟─1cda5c3f-4511-589e-a4ea-27f32a05d57d
# ╟─ac8e6b74-e2e8-5467-b0c2-dc591004f572
# ╟─49940b39-3989-56c6-851b-6ee6578ed7e0
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
