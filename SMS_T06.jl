### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ ce638dbc-ff13-5299-843f-b155eaa7ff49
# Packages
begin
	using PlutoUI, Random, Statistics, Markdown
end

# ╔═╡ f9f1d1de-3431-5370-a009-09b772a688b6
md"""
# Tutorial 06: Markov Chain Monte Carlo and the Gibbs Sampler
*Stochastic Modeling and Simulation*\
Date: 03.12.2026

Colours: ``\textcolor{#4477AA}{\text{blue}}`` target ``\Pi``, ``\textcolor{#EE7733}{\text{orange}}`` states of the chain, ``\textcolor{#AA3377}{\text{purple}}`` conditional distributions, ``\textcolor{#228833}{\text{green}}`` transition probabilities.
"""

# ╔═╡ 43e7ceba-7a2c-5594-8ce9-bbbdcbc95bc6
TableOfContents(title = "Contents", aside = true, depth = 2)

# ╔═╡ f27ebce8-753d-5006-ac33-0499ad233396
md"""
## 1. The problem

A chemical has leaked into a lake. The environmental authority must decide whether the swimming area ``A`` can stay open, and for this it needs **the fraction of the chemical that lies in ``A``**.

Neither the concentration ``c(y, z)`` at a position ``(y, z)`` nor the total amount ``C`` spilled is known. A boat can measure in two ways:

- a **bottle sample** gives ``c`` at **one point**;
- a **sensor towed along a straight line** gives ``c`` along the **whole line** ``z = \text{const}`` or ``y = \text{const}``.

How can this fraction be determined without mapping the whole lake?

!!! tip "The general problem"
    We have a function ``c(x) \ge 0``, the **unnormalised density**, that we can evaluate at any point. Dividing it by its total, the **normalising constant** ``\textcolor{#228833}{C}``, gives the **target** distribution ``\textcolor{#4477AA}{\Pi}``. With samples from ``\textcolor{#4477AA}{\Pi}``, averages follow by Monte Carlo:

    **(1)**
    ```math
    \textcolor{#4477AA}{\Pi(x)} = \frac{c(x)}{\textcolor{#228833}{C}}, \qquad \textcolor{#228833}{C} = \int c(x)\,dx, \qquad E_{\Pi}[f] \approx \frac{1}{N}\sum_{n=1}^{N} f(\textcolor{#EE7733}{x_n}), \quad \textcolor{#EE7733}{x_n} \sim \textcolor{#4477AA}{\Pi}.
    ```

    The difficulty: ``\textcolor{#228833}{C}`` is **unknown**, so ``\textcolor{#4477AA}{\Pi}`` is known only up to a constant factor. **How do we draw samples from ``\textcolor{#4477AA}{\Pi}`` without knowing ``\textcolor{#228833}{C}``?**

    Many other problems have the same form, often with many more variables: Bayesian posteriors, Boltzmann distributions in statistical physics and probabilistic image models are all known only up to their normalising constant.

For the lake example, ``x = (y, z)``, and the fraction in ``A`` is ``F_A = \int_A \textcolor{#4477AA}{\Pi(x)}\,dx``, estimated by the fraction of samples that fall in ``A``.
"""

# ╔═╡ e9a8f2ac-6a2d-5e9c-82fa-047baed99ed5
md"""
## 2. Curse of Dimensionality

Take the most familiar distribution, the standard Gaussian in ``d`` dimensions, ``c(x) = e^{-\|x\|^2/2}``, and accept–reject with the box ``[-4, 4]^d \times [0, 1]``. The acceptance probability is the volume under ``c`` divided by the volume of the box:

```math
\textcolor{#CC3311}{p_d} \approx 0.31^{\,d} .
```
"""

# ╔═╡ 86e09abc-4ef4-5804-b0a1-5c5b584787b1
md"""
!!! info "Use MCMC when"
    ``\Pi`` is known only up to ``C`` **and** the dimension is high or ``\Pi`` is complex (correlated, multimodal, irregular support). Examples: Bayesian posteriors with many parameters, the Ising model of statistical physics (``2^N`` spin configurations), image restoration (one variable per pixel).

!!! danger "Do not use MCMC when"
    a direct method exists (inversion, standard generators) or the dimension is low. Direct methods give **independent** samples; MCMC states are correlated. MCMC also cannot give ``C`` itself.
"""

# ╔═╡ ac7496a9-27fd-545e-a6b0-2b833865ec6b
md"""
## 3. The idea of MCMC

Tutorial 03: given ``\textcolor{#228833}{P}``, find ``\pi`` with ``\pi\textcolor{#228833}{P} = \pi``. MCMC reverses this: **given ``\textcolor{#4477AA}{\Pi}``, construct ``\textcolor{#228833}{P}`` with ``\textcolor{#4477AA}{\Pi}\textcolor{#228833}{P} = \textcolor{#4477AA}{\Pi}``**, run the chain, and average over its states.
"""

# ╔═╡ 55b633b6-094f-5c91-aac3-c7320a564861
md"""
Three candidate rules for moving from ``(y_n, z_n)``: along the line ``z = z_n``, go to the maximum of ``c``, go to a uniform point, or draw the new ``y`` in proportion to ``c(\cdot, z_n)``; then the same along ``y``.
"""

# ╔═╡ 99348f95-8253-5d1f-a9be-4398209cbed6
md"""
## 4. Conditions on the transition rule

Transition kernel ``\textcolor{#228833}{P_{ij}} = P(X_{n+1} = x_j \mid X_n = x_i)`` (Eq. 6.1). The chain must **reach the target ``\textcolor{#4477AA}{\Pi}`` from every start**. Two conditions together guarantee this:

| Condition | Meaning |
|:--|:--|
| **Stationarity** (6.2): ``\sum_i \textcolor{#228833}{P_{ij}}\,\textcolor{#4477AA}{\Pi(x_i)} = \textcolor{#4477AA}{\Pi(x_j)}``, i.e. ``\textcolor{#4477AA}{\Pi}\textcolor{#228833}{P} = \textcolor{#4477AA}{\Pi}`` | a chain that starts at ``\Pi`` stays at ``\Pi``: ``\Pi`` is a stationary distribution of the chain |
| **Ergodicity**: irreducible and aperiodic (Def. 3.5–3.7) | the chain has exactly one stationary distribution and approaches it from every start |

Neither condition is enough on its own:
- ergodic, but ``\Pi P \ne \Pi``: the chain approaches **its own** stationary distribution, which is not ``\Pi`` (matrix c in Figure 5);
- ``\Pi P = \Pi``, but not ergodic: the chain stays where it started (matrix d) or keeps oscillating (matrix e).

### Why detailed balance?

For three states we can simply compute ``\Pi P`` and compare. In MCMC this is impossible: the state space is huge or continuous (``2^{900}`` states for a ``30 \times 30`` black-and-white image), and ``\Pi`` itself needs ``C``. **Detailed balance** (6.3) replaces this global check by a local rule for every pair of states:

**(2)**
```math
\textcolor{#228833}{P_{ij}}\,\textcolor{#4477AA}{\Pi(x_i)} = \textcolor{#228833}{P_{ji}}\,\textcolor{#4477AA}{\Pi(x_j)} \quad\Longleftrightarrow\quad \frac{\textcolor{#228833}{P_{ij}}}{\textcolor{#228833}{P_{ji}}} = \frac{c(x_j)}{c(x_i)} .
```

Only two states and a ratio of ``c`` appear: ``C`` cancels. Summing (2) over ``i`` gives stationarity:

```math
\sum_i \textcolor{#228833}{P_{ij}}\,\textcolor{#4477AA}{\Pi(x_i)} = \textcolor{#4477AA}{\Pi(x_j)}\underbrace{\sum_i \textcolor{#228833}{P_{ji}}}_{=1} = \textcolor{#4477AA}{\Pi(x_j)} .
```

Detailed balance is **sufficient, not necessary** (matrix b). Test all conditions on five matrices for ``\Pi = (0.5, 0.3, 0.2)``:
"""

# ╔═╡ 1d5fbf57-86ff-5442-982a-d6678aa4bf3e
md"""
**Code 4.1. Find the bug.** `detailed_balance(P, Π)` should return `true` if Eq. (2) holds for every pair of states. There is a bug in code; correct it.
"""

# ╔═╡ 52364570-497e-5f59-8c27-c2a9c4a13996
function detailed_balance(P, Π)
	n = length(Π)
	for i in 1:n, j in 1:n
		if !isapprox(P[i, j] * Π[i], P[j, i] * Π[i]; atol = 1e-9)
			return false
		end
	end
	return true
end

# ╔═╡ d5c4daa0-a865-5efa-b5f7-bdf8e657e539
md"""
## 5. The Gibbs sampler

### 5.1 Joint, marginal, conditional

For two variables, the conditional distribution is the joint distribution at fixed ``z``, renormalised:

**(3)**
```math
\textcolor{#AA3377}{\Pi(y \mid z)} = \frac{\textcolor{#4477AA}{\Pi(y, z)}}{\Pi(z)} = \frac{c(y, z)}{\textcolor{#AA3377}{C(z)}}, \qquad \textcolor{#AA3377}{C(z)} = \sum_y c(y, z) \;\propto\; \Pi(z) \ \ \text{(marginal)}.
```

### 5.2 The algorithm

**(4)**
```math
\textcolor{#EE7733}{y_{n+1}} \sim \textcolor{#AA3377}{\Pi(y \mid z_n)}, \qquad \textcolor{#EE7733}{z_{n+1}} \sim \textcolor{#AA3377}{\Pi(z \mid y_{n+1})}.
```

Every draw is accepted. Step through it on a joint table first.
"""

# ╔═╡ 4086496a-dc28-5c88-bdb0-3fab3019126c
md"""
### 5.3 Continuous variables

For continuous ``y``, the conditional is the curve ``c(\cdot, z)`` renormalised by ``C(z) = \int c(y, z)\,dy``, and inversion gives ``y = F^{-1}(u \mid z)``.
"""

# ╔═╡ a61189d9-2f0c-5fc4-b93c-a4bc20cdb7dc
md"""
## 6. Many variables: scan order

For ``\Pi(x_1, \dots, x_K)``, update one variable (or a group) at a time from its **full conditional** (Section 6.1.1):

**(5)**
```math
\textcolor{#EE7733}{x_{k}} \sim \textcolor{#AA3377}{\Pi(x_k \mid x_1, \dots, x_{k-1}, x_{k+1}, \dots, x_K)} .
```

| Scan | Order | ``\Pi`` stationary | Detailed balance |
|:--|:--|:--|:--|
| fixed sequence | ``1 \to 2 \to \dots \to K \to 1 \dots`` | yes | in general no |
| random sequence | random ``k`` at each update | yes | yes, for certain variants |
| grouped | e.g. ``\Pi(x_1, x_2 \mid x_3) \to \Pi(x_3 \mid x_1, x_2)`` | yes | depends on the scan |

Figure 9 runs four scans side by side on a three-dimensional Gaussian. For a Gaussian, every (group) conditional is again Gaussian; each panel shows the conditional it has just sampled.
"""

# ╔═╡ 13a24114-8e4d-4e9a-bf94-4717aa67383d
md"""
!!! info "Which scan is best?"
    There is no single best scan; all of them have ``\Pi`` as stationary distribution, and they differ only in **speed**:
    - **Grouping** is fastest when strongly correlated variables are updated together, but each grouped draw is more expensive, and the joint conditional must be available.
    - **Fixed** and **random** scans are similar in practice. A fixed scan updates every variable exactly once per sweep; a random scan may update one variable twice and skip another, but it can satisfy detailed balance.
    - For weakly correlated variables, the order hardly matters.
"""

# ╔═╡ 1a19a604-908d-4512-9636-b42fdc365ea0
md"""
**Code 6.2. Read.** A random-scan step for two variables. `sample_index(w, rng)` returns an index ``k`` with probability ``w_k / \sum_j w_j``.
"""

# ╔═╡ 636e8b24-8bf9-53db-875a-9fd2194df302
md"""
## 7. When the Gibbs sampler struggles

Every update moves parallel to one axis, by a step of the size of the conditional distribution.
"""

# ╔═╡ 10c1947e-1192-5d1b-8fcd-509209258a17
md"""
## Summary

| Topic | Key statement |
|:--|:--|
| Problem | sample ``\Pi = c/C``, ``C`` unknown, high dimension |
| MCMC | construct ``P`` with ``\Pi P = \Pi``; average over the chain |
| Conditions | stationarity (``\Pi P = \Pi``): a chain started at ``\Pi`` stays there; ergodicity: one stationary distribution, approached from every start; both: the chain reaches ``\Pi`` |
| Detailed balance | ``P_{ij}/P_{ji} = c(x_j)/c(x_i)``: local, needs no ``C``, implies stationarity |
| Gibbs | ``y_{n+1} \sim \Pi(y \mid z_n)``, ``z_{n+1} \sim \Pi(z \mid y_{n+1})``; conditional = joint / marginal |
| Scans | fixed, random, grouped; every variable must be updated |
| Limits | strong correlation, separated modes, conditionals not available |
"""

# ╔═╡ 29b40871-7c38-5b8d-8666-544b3dfa5769
md"""
## Practice questions
"""

# ╔═╡ 63e1631c-62b7-5b02-9e1e-f0498a1a3655
md"""
## References

- I. F. Sbalzarini and C. Zechner, *Stochastic Modeling and Simulation*, lecture notes, TU Dresden, Chapters 3 and 6.
- C. P. Robert and G. Casella, *Monte Carlo Statistical Methods*, 2nd ed., Springer, 2004, Chapters 9–10.
"""

# ╔═╡ 5b8c67e3-eefb-5f92-b487-f9f569e01ef0
# Page style: figures, interactive figures and questions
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
.pc.pc-fig{min-width:0;max-width:none;width:322px;box-sizing:border-box;font-size:11.6px;line-height:1.5;padding:5px 0}
.pc-ln.pc-on{background:#fde9d6}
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
.pluto-docs-binding{display:none}
pluto-output table td,pluto-output table th{font-family:inherit !important;font-size:.95rem}
</style>"""

# ╔═╡ 1785d752-7f7f-56b7-adb4-84b1feaebae4
# Display helpers
begin
	tohtml(x) = sprint(show, MIME"text/html"(), x)    # the HTML of any displayable value
	xesc(s) = replace(string(s), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
	figure(img, caption) = HTML("<div class=\"fg\">" * tohtml(img) * "<div class=\"fg-cap\">" * tohtml(caption) * "</div></div>")
end;

# ╔═╡ da16cb4d-9a3e-5167-978f-38c0dc73793f
figure(html"""<svg class="fig" viewBox="0 0 650 150" width="650" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">
<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>
<g stroke-width="1.6"><rect x="2" y="10" width="143" height="80" rx="5" stroke="#4477AA" fill="#eef3f9"/><rect x="169" y="10" width="143" height="80" rx="5" stroke="#228833" fill="#edf6ef"/><rect x="336" y="10" width="143" height="80" rx="5" stroke="#EE7733" fill="#fdf1e7"/><rect x="503" y="10" width="143" height="80" rx="5" stroke="#222" fill="#f4f4f1"/></g>
<g font-size="12.5" font-weight="600" text-anchor="middle"><text x="73" y="30" fill="#4477AA">1 · target</text><text x="240" y="30" fill="#228833">2 · transition rule</text><text x="407" y="30" fill="#EE7733">3 · run the chain</text><text x="574" y="30" fill="#222">4 · average</text></g>
<g font-size="14.5" text-anchor="middle" font-family="Georgia,serif" font-style="italic"><text x="73" y="57" fill="#4477AA">Π(x) = c(x)/C</text><text x="240" y="57" fill="#228833">Π P = Π</text><text x="407" y="57" fill="#EE7733">x₀ → x₁ → x₂ …</text><text x="574" y="57" fill="#222">(1/N) Σ f(xₙ)</text></g>
<g font-size="11.5" fill="#555" text-anchor="middle"><text x="73" y="78">c known, C unknown</text><text x="240" y="78">Sections 4 and 5</text><text x="407" y="78">xₙ₊₁ ∼ row xₙ of P</text><text x="574" y="78">≈ E[f] under Π</text></g>
<g stroke="#555" stroke-width="1.5" marker-end="url(#ah)"><line x1="146" y1="52" x2="167" y2="52"/><line x1="313" y1="52" x2="334" y2="52"/><line x1="480" y1="52" x2="501" y2="52"/></g>
<g fill="none" stroke="#999" stroke-width="1.2"><path d="M171 102 v6 h306 v-6"/><path d="M505 102 v6 h139 v-6"/></g>
<g font-size="13" font-weight="600" text-anchor="middle"><text x="324" y="130" fill="#EE7733">Markov chain …</text><text x="574" y="130" fill="#222">… Monte Carlo</text></g>
</svg>""", md"**Figure 3.** MCMC = Markov chain + Monte Carlo.")

# ╔═╡ ef7cdee5-2c1a-5f24-b847-05f47494d311
# Interactive figures: the drawing code (MCJS, below) runs in the browser, so every run uses new random numbers
begin
	struct Widget
		kind::String          # name of the figure in MCJS
		caption::Markdown.MD
	end
	widget(kind; caption) = Widget(kind, caption)
	function Base.show(io::IO, ::MIME"text/html", w::Widget)
		print(io, """<div class="mcw"><div class="mc-in"></div><div class="fg-cap">$(tohtml(w.caption))</div>
		<script>
		const root = currentScript.parentElement.querySelector(".mc-in");
		for (let i = 0; !window.MC && i < 200; i++) await new Promise(r => setTimeout(r, 50));
		window.MC.$(w.kind)(root, {}, invalidation);
		</script></div>""")
	end
	mc_library() = HTML("<script>" * MCJS * "</script>")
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
	return { stop };
}
// elapsed animation time in ms; pauses do not count
function timer() {
	let t = 0, last = null;
	return { reset() { t = 0; last = null; }, ms() { const now = performance.now(); if (last !== null) t += Math.min(now - last, 100); last = now; return t; } };
}

// ---------- the running example: concentration c(y, z) in a lake on the unit square ----------
// y points east, z north; c = 0 on land. The grid has n × n cells; g[j * n + i] is c at column i (y) and row j (z).
const rgauss = (dy, dz, su, sv, a) => { const u = dy * Math.cos(a) + dz * Math.sin(a), v = -dy * Math.sin(a) + dz * Math.cos(a); return Math.exp(-0.5 * ((u / su) ** 2 + (v / sv) ** 2)); };
function inLake(y, z) {
	const dy = y - 0.5, dz = z - 0.5, r = Math.hypot(dy, dz), th = Math.atan2(dz, dy);
	return r < 0.41 + 0.045 * Math.cos(2 * th - 0.6) + 0.03 * Math.sin(3 * th + 0.4) + 0.018 * Math.cos(5 * th + 1.1);
}
const conc = (y, z) => inLake(y, z) ? 0.025 + rgauss(y - 0.36, z - 0.60, 0.13, 0.055, -0.35) + 0.55 * rgauss(y - 0.66, z - 0.30, 0.055, 0.055, 0) : 0;
const AREA = { y0: 0.56, y1: 0.74, z0: 0.22, z1: 0.34 };   // the region A
const OUTFALL = [0.13, 0.69];
const inSwim = (s, n) => { const y = (s.y + 0.5) / n, z = (s.z + 0.5) / n; return y >= AREA.y0 && y <= AREA.y1 && z >= AREA.z0 && z <= AREA.z1; };
let LAKE = null;
function makeGrid() {
	if (LAKE) return LAKE;
	const n = 100, g = new Float64Array(n * n); let max = 0, sum = 0, FS = 0;
	for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const v = conc((i + 0.5) / n, (j + 0.5) / n); g[j * n + i] = v; max = Math.max(max, v); sum += v; }
	for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) if (inSwim({ y: i, z: j }, n)) FS += g[j * n + i] / sum;
	// cumulative sums along every line z = const (R) and y = const (Q): ready for sampling the conditionals by inversion
	const R = new Float64Array(n * (n + 1)), Q = new Float64Array(n * (n + 1));
	for (let j = 0; j < n; j++) { let s = 0; for (let i = 0; i < n; i++) { R[j * (n + 1) + i] = s; s += g[j * n + i]; } R[j * (n + 1) + n] = s; }
	for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) { Q[i * (n + 1) + j] = s; s += g[j * n + i]; } Q[i * (n + 1) + n] = s; }
	return (LAKE = { n, g, fn: conc, max, sum, R, Q, FS });
}
// draw an index with probability proportional to the weights of one line (inversion on cumulative sums); −1 if all weights are 0
function drawLine(P, off, n, u = U()) {
	const tot = P[off + n]; if (!(tot > 0)) return -1;
	u *= tot; let lo = 0, hi = n - 1;
	while (lo < hi) { const m = (lo + hi + 1) >> 1; if (P[off + m] <= u) lo = m; else hi = m - 1; }
	return lo;
}
// update one coordinate of the state s. 'gibbs': draw from the conditional; 'max': go to the maximum; 'flat': uniform on the line
function update(G, s, which, rule = 'gibbs') {
	const n = G.n;
	if (rule === 'gibbs') { const k = which === 'y' ? drawLine(G.R, s.z * (n + 1), n) : drawLine(G.Q, s.y * (n + 1), n); if (k >= 0) s[which] = k; return; }
	let best = -1, bv = 0; const wet = [];
	for (let k = 0; k < n; k++) { const v = which === 'y' ? G.g[s.z * n + k] : G.g[k * n + s.y]; if (v > bv) { bv = v; best = k; } if (v > 0) wet.push(k); }
	if (best >= 0) s[which] = rule === 'max' ? best : wet[Math.floor(U() * wet.length)];
}
const lineVals = (G, which, at) => Array.from({ length: G.n }, (_, k) => (which === 'y' ? G.g[at * G.n + k] : G.g[k * G.n + at]));
const binOf = (s, n, K) => Math.floor(s.z * K / n) * K + Math.floor(s.y * K / n);

// ---------- maps: land in sand, low values nearly white, high values dark blue ----------
const CMAP = [[0, [244, 248, 252]], [0.2, [208, 225, 242]], [0.45, [140, 184, 222]], [0.7, [66, 134, 194]], [1, [16, 66, 128]]];
const LANDRGB = [235, 232, 223], SHORERGB = [150, 148, 138];
function cmap(t) {
	t = Math.max(0, Math.min(1, t));
	for (let k = 1; k < CMAP.length; k++) if (t <= CMAP[k][0]) { const [a, ca] = CMAP[k - 1], [b, cb] = CMAP[k], f = (t - a) / (b - a); return ca.map((v, i) => Math.round(v + (cb[i] - v) * f)); }
	return CMAP[CMAP.length - 1][1];
}
// the lake as an m × m image; hide: show the water only; values: a coarse K × K histogram instead of c
function mapCanvas(G, m, hide = false, values = null, vmax = null) {
	const id = '_m' + m + hide; if (!values && G[id]) return G[id];
	const c = document.createElement('canvas'); c.width = m; c.height = m; const x = c.getContext('2d'), im = x.createImageData(m, m);
	const K = values ? Math.round(Math.sqrt(values.length)) : 0, wet = (i, j) => inLake((i + 0.5) / m, (j + 0.5) / m);
	for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) {
		const y = (i + 0.5) / m, z = (j + 0.5) / m, p = ((m - 1 - j) * m + i) * 4;
		const rgb = !wet(i, j) ? ((wet(i - 1, j) || wet(i + 1, j) || wet(i, j - 1) || wet(i, j + 1)) ? SHORERGB : LANDRGB)
			: hide ? CMAP[0][1] : values ? cmap(Math.pow(values[Math.floor(z * K) * K + Math.floor(y * K)] / vmax, 0.7)) : cmap(Math.pow(G.fn(y, z) / G.max, 0.7));
		im.data.set([...rgb, 255], p);
	}
	x.putImageData(im, 0, 0);
	if (!values) G[id] = c;
	return c;
}
// the unit square drawn at (X0, Y0) with side S
class View {
	constructor(cv, X0, Y0, S, G) { Object.assign(this, { x: cv.x, X0, Y0, S, G }); }
	X(y) { return this.X0 + y * this.S; }
	Y(z) { return this.Y0 + this.S - z * this.S; }
	px(i) { return this.X((i + 0.5) / this.G.n); }
	pz(j) { return this.Y((j + 0.5) / this.G.n); }
	map(hide = false, values = null, vmax = null) { this.x.imageSmoothingEnabled = !!values; this.x.drawImage(mapCanvas(this.G, Math.round(this.S), hide, values, vmax), this.X0, this.Y0, this.S, this.S); }
	frame() { this.x.strokeStyle = '#555'; this.x.lineWidth = 1; this.x.strokeRect(this.X0 - 0.5, this.Y0 - 0.5, this.S + 1, this.S + 1); }
	swim() {   // the region A, dashed
		const x = this.x, a = this.X(AREA.y0), b = this.Y(AREA.z1), w = this.X(AREA.y1) - a, hh = this.Y(AREA.z0) - b;
		x.save(); x.setLineDash([4, 3]); x.strokeStyle = C.ink; x.lineWidth = 1.4; x.strokeRect(a, b, w, hh); x.restore();
		haloText(x, 'A', a + w + 5, b + 7, C.ink, 13, 700);
	}
	outfall() { const x = this.x, X = this.X(OUTFALL[0]), Y = this.Y(OUTFALL[1]); x.fillStyle = '#555'; x.fillRect(X - 9, Y - 2, 10, 4); haloText(x, 'outfall', X - 10, Y - 11, '#555', 11, 600); }
	rowLine(j, c, lw = 2, alpha = 1) { const x = this.x; x.globalAlpha = alpha; x.strokeStyle = c; x.lineWidth = lw; x.beginPath(); x.moveTo(this.X0, this.pz(j)); x.lineTo(this.X0 + this.S, this.pz(j)); x.stroke(); x.globalAlpha = 1; }
	colLine(i, c, lw = 2, alpha = 1) { const x = this.x; x.globalAlpha = alpha; x.strokeStyle = c; x.lineWidth = lw; x.beginPath(); x.moveTo(this.px(i), this.Y0); x.lineTo(this.px(i), this.Y0 + this.S); x.stroke(); x.globalAlpha = 1; }
	dot(s, c = C.orange, r = 4, ring = '#fff') { const x = this.x; dotAt(x, this.px(s.y), this.pz(s.z), r, c); if (ring) { x.strokeStyle = ring; x.lineWidth = 1.2; x.stroke(); } }
	cross(s, c, r = 2.6) { crossAt(this.x, this.px(s.y), this.pz(s.z), r, c); }
	path(S, c, lw, alpha) {   // the path of a chain through the states S
		const x = this.x; if (S.length < 2) return;
		x.strokeStyle = c; x.lineWidth = lw; x.globalAlpha = alpha; x.lineJoin = 'round';
		x.beginPath(); S.forEach(s => x.lineTo(this.px(s.y), this.pz(s.z))); x.stroke(); x.globalAlpha = 1;
	}
	clip(fn) { const x = this.x; x.save(); x.beginPath(); x.rect(this.X0, this.Y0, this.S, this.S); x.clip(); fn(); x.restore(); }
}
// c along one line as a filled curve; mark: index of the drawn value (−1: none)
function profile(p, vals, mark, c) {
	const x = p.x, n = vals.length, m = Math.max(...vals) || 1, bw = p.W / n, Yv = v => p.t + p.H - v / (1.1 * m) * p.H;
	x.fillStyle = c; x.globalAlpha = 0.25; x.beginPath(); x.moveTo(p.l, p.t + p.H);
	vals.forEach((v, k) => x.lineTo(p.l + (k + 0.5) * bw, Yv(v))); x.lineTo(p.l + p.W, p.t + p.H); x.closePath(); x.fill(); x.globalAlpha = 1;
	x.strokeStyle = c; x.lineWidth = 1.8; x.beginPath(); vals.forEach((v, k) => x.lineTo(p.l + (k + 0.5) * bw, Yv(v))); x.stroke();
	if (mark >= 0) { const X = p.l + (mark + 0.5) * bw; x.strokeStyle = C.orange; x.lineWidth = 2.5; x.beginPath(); x.moveTo(X, p.t + p.H); x.lineTo(X, Yv(vals[mark])); x.stroke(); dotAt(x, X, Yv(vals[mark]), 5, C.orange); }
}

// ===================================================================== Figure 1: what can be measured, and accept–reject in three dimensions
function spill(root, o, invalidation) {
	const G = makeGrid(), n = G.n, S = 300;
	const cv = canvas(320, 320), pc = canvas(326, 320);
	const TABS = [['bottle', 'c at a point'], ['y', 'c along y (z fixed)'], ['z', 'c along z (y fixed)'], ['ar', 'Accept–reject']];
	let tab = 'bottle', show = false, M = [], last = null, mu = 1.2, AR = [], acc = 0, tot = 0;
	const tabs = h('div', { class: 'mc-tabs' }, ...TABS.map(([k, t]) => button(t, () => { tab = k; setup(); draw(); })));
	const ctl = h('div'), read = h('div', { class: 'mc-read' });
	root.append(tabs, ctl, row(cv, pc), read);
	const V = new View(cv, 10, 10, S, G);
	const wet = []; for (let k = 0; k < n * n; k++) if (G.g[k] > 0) wet.push(k);
	function setup() {
		[...tabs.children].forEach((b, i) => b.classList.toggle('on', TABS[i][0] === tab));
		ctl.innerHTML = '';
		if (tab === 'ar') {
			ctl.append(bar(slider('Bound μ', 0.3, 3, 0.05, mu, v => { mu = v; AR = []; acc = 0; tot = 0; draw(); }, v => v.toFixed(2)),
				button('Propose 1', () => { propose(1); draw(); }), button('Propose 100', () => { propose(100); draw(); }), button('Propose 2000', () => { propose(2000); draw(); }),
				button('Clear', () => { AR = []; acc = 0; tot = 0; draw(); })));
		} else {
			const box = h('input', { type: 'checkbox' }); box.checked = show; box.onchange = () => { show = box.checked; draw(); };
			ctl.append(bar(h('label', {}, box, ' show c everywhere (unknown in practice)'), button('Clear', () => { M = []; last = null; draw(); })));
		}
	}
	function propose(k) {
		for (let r = 0; r < k; r++) {
			const q = wet[Math.floor(U() * wet.length)], s = { y: q % n, z: Math.floor(q / n) }, hgt = U() * mu, c = G.g[q], ok = hgt <= c;
			tot++; if (ok) acc++; AR.push({ s, hgt, c, ok }); if (AR.length > 3000) AR.shift();
		}
	}
	cv.c.style.cursor = 'crosshair';
	cv.c.onpointerdown = e => {
		if (tab === 'ar') return;
		const r = cv.c.getBoundingClientRect(), X = (e.clientX - r.left) * cv.w / r.width, Y = (e.clientY - r.top) * cv.h / r.height;
		const s = { y: Math.max(0, Math.min(n - 1, Math.floor((X - 10) / S * n))), z: Math.max(0, Math.min(n - 1, Math.floor((S + 10 - Y) / S * n))) };
		last = { mode: tab, s }; M.push(last); draw();
	};
	function strip(m) {
		const x = cv.x, vals = lineVals(G, m.mode, m.mode === 'y' ? m.s.z : m.s.y);
		for (let k = 0; k < n; k++) {
			if (!(vals[k] > 0)) continue;
			x.fillStyle = `rgb(${cmap(Math.pow(vals[k] / G.max, 0.7))})`;
			if (m.mode === 'y') x.fillRect(V.px(k) - 1.6, V.pz(m.s.z) - 3, 3.3, 6); else x.fillRect(V.px(m.s.y) - 3, V.pz(k) - 1.6, 6, 3.3);
		}
		x.strokeStyle = C.purple; x.lineWidth = m === last ? 1.6 : 0.8;
		if (m.mode === 'y') x.strokeRect(V.X0, V.pz(m.s.z) - 3.5, S, 7); else x.strokeRect(V.px(m.s.y) - 3.5, V.Y0, 7, S);
	}
	// oblique view of the surface c(y, z) as east–west profiles, drawn from back to front
	function view3d() {
		const x = pc.x, top = Math.max(mu, G.max), hs = 150 / top, W = 220, X0 = 22, Y0 = 300, dx = 82, dy = 108;
		const P = (y, z, hh) => [X0 + y * W + z * dx, Y0 - z * dy - hh * hs];
		const plane = (hh, fill, stroke) => { x.beginPath(); [[0, 0], [1, 0], [1, 1], [0, 1]].forEach(([a, b]) => x.lineTo(...P(a, b, hh))); x.closePath(); if (fill) { x.fillStyle = fill; x.fill(); } if (stroke) { x.strokeStyle = stroke; x.lineWidth = 1; x.stroke(); } };
		plane(0, '#f4f2ec', '#bbb');
		for (let j = n - 2; j >= 0; j -= 3) {
			const z = (j + 0.5) / n, vals = lineVals(G, 'y', j);
			x.beginPath(); x.moveTo(...P(0, z, 0));
			for (let i = 0; i < n; i += 2) x.lineTo(...P((i + 0.5) / n, z, Math.min(vals[i], 1e9)));
			x.lineTo(...P(1, z, 0)); x.closePath(); x.fillStyle = '#fff'; x.fill();
			x.beginPath(); for (let i = 0; i < n; i += 2) x.lineTo(...P((i + 0.5) / n, z, vals[i])); x.strokeStyle = C.blue; x.lineWidth = 1; x.stroke();
			if (mu < G.max) { x.beginPath(); let on = false; for (let i = 0; i < n; i += 2) { if (vals[i] > mu) { const p = P((i + 0.5) / n, z, vals[i]); on ? x.lineTo(...p) : x.moveTo(...p); on = true; } else on = false; } x.strokeStyle = C.red; x.lineWidth = 2; x.stroke(); }
		}
		x.save(); x.setLineDash([5, 3]); plane(mu, 'rgba(68,119,170,0.06)', '#555'); x.restore();
		text(x, 'μ', ...P(1, 0, mu).map((v, i) => v + (i ? -2 : 6)), '#555', 14, 700);
		AR.slice(-150).forEach(a => {
			const [X, Y] = P((a.s.y + 0.5) / n, (a.s.z + 0.5) / n, a.hgt), [Xb, Yb] = P((a.s.y + 0.5) / n, (a.s.z + 0.5) / n, 0);
			if (a === AR[AR.length - 1]) { x.strokeStyle = a.ok ? C.orange : C.red; x.lineWidth = 1.2; x.setLineDash([3, 2]); x.beginPath(); x.moveTo(Xb, Yb); x.lineTo(X, Y); x.stroke(); x.setLineDash([]); }
			if (a.ok) dotAt(x, X, Y, a === AR[AR.length - 1] ? 5 : 2.6, C.orange); else { x.strokeStyle = C.red; x.lineWidth = 1.2; const r = a === AR[AR.length - 1] ? 4.5 : 2.4; x.beginPath(); x.moveTo(X - r, Y - r); x.lineTo(X + r, Y + r); x.moveTo(X + r, Y - r); x.lineTo(X - r, Y + r); x.stroke(); }
		});
		text(x, 'proposals (y, z, h) in the box of height μ', 8, 12, C.ink, 12.5, 600);
		text(x, 'blue: surface c(y, z)', 8, 30, C.blue, 12);
		if (mu < G.max) text(x, 'red: c > μ, cut off by the bound μ', 8, 46, C.red, 12);
	}
	function draw() {
		clearCv(cv); clearCv(pc); const px = pc.x;
		if (tab === 'ar') {
			V.map(); V.frame(); V.swim();
			AR.slice(-600).forEach(a => a.ok ? V.dot(a.s, C.orange, 2.4, null) : V.cross(a.s, C.red, 2));
			const L = AR[AR.length - 1];
			if (L) { L.ok ? V.dot(L.s, C.orange, 5.5) : V.cross(L.s, C.red, 5); }
			haloText(cv.x, 'top view: ● accepted  ✕ rejected', 18, 300, C.ink, 12, 600);
			view3d();
			const best = G.sum / (G.max * wet.length);
			say(read, (L ? `<div>last proposal: (y, z) = (${((L.s.y + 0.5) / n).toFixed(2)}, ${((L.s.z + 0.5) / n).toFixed(2)}) uniform on the support, height ${col(C.ink, 'h = uμ = ' + L.hgt.toFixed(3))}, ${col(C.blue, 'c(y, z) = ' + L.c.toFixed(3))} ⇒ ${L.ok ? col(C.orange, '<b>h ≤ c: accept</b>') : col(C.red, '<b>h > c: reject</b>')}</div>` : '<div>Press <b>Propose 1</b>.</div>') +
				`<div>proposals <b>${sep(tot)}</b> · accepted <b style="color:${C.orange}">${sep(acc)}</b> · rate <b>${tot ? (100 * acc / tot).toFixed(1) : '–'} %</b> (best possible ${(100 * best).toFixed(1)} %, at μ = max c = ${G.max.toFixed(2)})</div>`);
			return;
		}
		V.map(!show); V.frame(); V.outfall(); V.swim();
		M.filter(m => m.mode !== 'bottle').forEach(strip);
		M.filter(m => m.mode === 'bottle').forEach(m => { const v = G.g[m.s.z * n + m.s.y]; V.dot(m.s, `rgb(${cmap(Math.pow(v / G.max, 0.7))})`, m === last ? 6 : 4.5, C.orange); });
		if (!M.length) haloText(cv.x, 'click to evaluate c', 24, 300, C.ink, 12.5, 500);
		if (!last || last.mode === 'bottle') {
			if (last) { const v = G.g[last.s.z * n + last.s.y]; text(px, `c(${((last.s.y + 0.5) / n).toFixed(2)}, ${((last.s.z + 0.5) / n).toFixed(2)}) = ${v.toFixed(3)}`, 12, 40, C.blue, 22, 600); }
			text(px, 'Point evaluation: one number c(y, z).', 12, 90, C.ink, 13); text(px, 'Nothing about c elsewhere.', 12, 108, C.ink, 13);
			text(px, 'Unknown: c everywhere, and C.', 12, 150, C.red, 13, 600);
		} else {
			const isY = last.mode === 'y', at = isY ? last.s.z : last.s.y, vals = lineVals(G, last.mode, at), sm = vals.reduce((a, b) => a + b, 0) / n;
			const p = new Plot(pc, { xr: [0, 1], yr: [0, 1], l: 40, r: 12, t: 56, b: 46, xlabel: isY ? 'y (east)' : 'z (north)', ylabel: 'c', xticks: [0, 0.5, 1], yticks: [] });
			text(px, isY ? `c(y, z) at fixed z = ${((at + 0.5) / n).toFixed(2)}` : `c(y, z) at fixed y = ${((at + 0.5) / n).toFixed(2)}`, 12, 18, C.purple, 14, 600);
			text(px, `∝ conditional ${isY ? 'Π(y | z)' : 'Π(z | y)'}; area ${isY ? 'C(z)' : 'C(y)'} = ${sm.toFixed(4)}`, 12, 38, C.purple, 12.5);
			profile(p, vals, -1, C.purple); p.axes();
		}
		const nb = M.filter(m => m.mode === 'bottle').length;
		say(read, `<div>point evaluations <b>${nb}</b> · evaluations along a line <b>${M.length - nb}</b> · dashed: region <i>A</i></div>`);
	}
	setup(); draw();
}

// ===================================================================== Figure 4: three candidate transition rules, one chain each
const RULES = [['gibbs', 'draw ∝ c along the line'], ['max', 'go to the maximum of c on the line'], ['flat', 'go anywhere on the line, uniformly']];
function idea(root, o, invalidation) {
	const G = makeGrid(), n = G.n, NMAX = 20000;
	const cv = canvas(320, 320), pc = canvas(326, 320), V = new View(cv, 10, 10, 300, G);
	let rule = 'gibbs', start = 'far', s, path, N, inA, est, tm = timer();
	root.append(bar(select('Rule', RULES, rule, v => { rule = v; reset(); }),
		select('Start', [['far', 'far from the mass of Π'], ['mode', 'at the mode of Π']], start, v => { start = v; reset(); })), row(cv, pc));
	const ctl = controls(root, invalidation, { step, reset, done: () => N >= NMAX });
	function reset() {
		ctl?.stop(); tm.reset();
		s = start === 'far' ? { y: 80, z: 66 } : { y: 36, z: 60 };
		path = [{ ...s }]; N = 0; inA = 0; est = []; draw();
	}
	function step() {
		const t = tm.ms(), want = Math.min(NMAX, Math.floor(t < 5000 ? t / 250 : 20 * Math.exp((t - 5000) / 1100)));
		while (N < want) {
			const z0 = s.z; update(G, s, 'y', rule); path.push({ y: s.y, z: z0 }); update(G, s, 'z', rule); path.push({ ...s });
			if (path.length > 160) path.splice(0, path.length - 160);
			N++; if (inSwim(s, n)) inA++; if (record(N, NMAX)) est.push([N, inA / N]);
		}
		draw(); return N < NMAX;
	}
	function draw() {
		clearCv(cv); V.map(); V.frame(); V.swim();
		V.clip(() => V.path(path.slice(-60), C.orange, 1.5, 0.9)); V.dot(s, C.orange, 5);
		haloText(cv.x, `n = ${sep(N)} states`, 18, 26, C.ink, 13.5, 600);
		clearCv(pc);
		const p = new Plot(pc, { xr: [1, NMAX], yr: [0, 0.5], xlog: true, l: 46, r: 12, t: 34, b: 46, xlabel: 'number of states n', ylabel: 'fraction of states in A' });
		p.axes(); text(pc.x, 'Fraction of the states that lie in A', p.l, 14, C.ink, 13, 600);
		p.clip(() => { p.line([1, NMAX], [G.FS, G.FS], C.blue, 1.6, [6, 4]); p.line(est.map(e => e[0]), est.map(e => e[1]), C.orange, 2); });
		haloText(pc.x, `true F_A = ${G.FS.toFixed(3)}`, p.X(NMAX) - 4, p.Y(G.FS) - 10, C.blue, 12, 600, 'right');
	}
	reset();
}

// ===================================================================== Figure 5.1: one transect, its conditional distribution, and inversion
function transect(root, o, invalidation) {
	const G = makeGrid(), n = G.n, S = 300;
	const cv = canvas(320, 320), pc = canvas(326, 320);
	let dir = 'y', at = Math.round(0.6 * n), u = 0.5;
	const us = slider('u', 0, 1, 0.001, u, v => { u = v; draw(); }, v => v.toFixed(3));
	const ats = slider('Value of the fixed variable', 0.1, 0.9, 0.01, 0.6, v => { at = Math.min(n - 1, Math.floor(v * n)); draw(); }, v => v.toFixed(2));
	const eq = h('div', { class: 'mc-eq' });
	root.append(bar(select('Conditional', [['y', 'Π(y | z): z fixed, draw y'], ['z', 'Π(z | y): y fixed, draw z']], dir, v => { dir = v; draw(); }), ats),
		bar(us, button('Draw u ∼ U(0, 1)', () => { u = U(); us.querySelector('input').value = u; us.querySelector('b').textContent = u.toFixed(3); draw(); })), row(cv, pc), eq);
	const V = new View(cv, 10, 10, S, G);
	function draw() {
		const vals = lineVals(G, dir, at), tot = vals.reduce((a, b) => a + b, 0), cum = []; let s = 0;
		vals.forEach(v => { cum.push(tot ? (s += v) / tot : 0); });
		const k = tot ? Math.max(0, cum.findIndex(c => c >= u)) : -1, a = (at + 0.5) / n, isY = dir === 'y', v1 = isY ? 'y' : 'z', v2 = isY ? 'z' : 'y';
		clearCv(cv); V.map(); V.frame(); V.swim();
		isY ? V.rowLine(at, C.purple, 2.2) : V.colLine(at, C.purple, 2.2);
		if (k >= 0) V.dot(isY ? { y: k, z: at } : { y: at, z: k }, C.orange, 5.5);
		haloText(cv.x, `${v2} = ${a.toFixed(2)} fixed`, 18, 26, C.purple, 13, 600);
		clearCv(pc); const x = pc.x;
		const p = new Plot(pc, { xr: [0, 1], yr: [0, 1], l: 46, r: 12, t: 26, b: 178, xticks: [], yticks: [] });
		text(x, `1. joint c(y, z) at fixed ${v2}; area = C(${v2})`, 12, 12, C.purple, 12.5, 600);
		profile(p, vals, k, C.purple); p.axes();
		const q = new Plot(pc, { xr: [0, 1], yr: [0, 1], l: 46, r: 12, t: 176, b: 40, xlabel: v1, yticks: [0, 1], xticks: [0, 0.5, 1] });
		text(x, `2. distribution function F(${v1} | ${v2}); invert at u`, 12, 162, C.purple, 12.5, 600);
		q.axes();
		q.clip(() => {
			q.line(cum.map((_, i) => (i + 1) / n), cum, C.purple, 2);
			if (k >= 0) { const X = (k + 0.5) / n; q.line([0, X], [u, u], C.orange, 1.8, [5, 3]); q.line([X, X], [u, 0], C.orange, 1.8, [5, 3]); q.dot(X, u, C.orange, 4.5); }
		});
		if (k >= 0) text(x, 'u', q.l - 18, q.Y(u), C.orange, 13, 700);
		eq.innerHTML = `${col(C.blue, `Π(${v1} | ${v2})`)} = ${col(C.purple, `c(y, z)`)} / ${col(C.purple, `C(${v2})`)} &nbsp;with&nbsp; ${col(C.purple, `C(${v2}) = ∫ c(y, z) d${v1}`)} = ${tot ? (tot / n).toFixed(4) : '0'} &nbsp;&nbsp;·&nbsp;&nbsp; ${col(C.orange, `${v1} = F<sup>−1</sup>(u | ${v2})`)} = ${k >= 0 ? ((k + 0.5) / n).toFixed(3) : '–'}`;
	}
	draw();
}

// ===================================================================== Figure 7: the Gibbs sampler on a continuous target
const GIBBS_PC = [
	`choose ${col(C.orange, '(y<sub>0</sub>, z<sub>0</sub>)')} with Π(y<sub>0</sub>, z<sub>0</sub>) > 0`,
	`for n = 0, 1, …, N − 1`,
	`    draw ${col(C.orange, 'y<sub>n+1</sub>')} ∼ ${col(C.purple, 'Π(y | z<sub>n</sub>)')}`,
	`    draw ${col(C.orange, 'z<sub>n+1</sub>')} ∼ ${col(C.purple, 'Π(z | y<sub>n+1</sub>)')}`,
	`return (1/N) Σ<sub>n</sub> f(${col(C.orange, 'y<sub>n</sub>, z<sub>n</sub>')})  ≈ E<sub>Π</sub>[f]`];
function pcBox(lines, title) {
	const b = h('div', { class: 'pc pc-fig' }, h('div', { class: 'pc-head' }, title));
	const L = lines.map((s, i) => { const e = h('div', { class: 'pc-ln' }); e.innerHTML = `<span class="pc-no">${i + 1}</span><code>${s}</code>`; b.append(e); return e; });
	return { el: b, on(...ks) { L.forEach((e, i) => e.classList.toggle('pc-on', ks.includes(i + 1))); } };
}
function gibbs(root, o, invalidation) {
	const G = makeGrid(), n = G.n, S = 300, K = 25, NMAX = 20000;
	const cv = canvas(320, 320), pc = canvas(322, 132), hc = canvas(650, 170);
	let s, s0 = { y: Math.round(0.8 * n), z: Math.round(0.66 * n) }, path, cnt, N, inS, est, phase, last, tm = timer(), tnext;
	const PC = pcBox(GIBBS_PC, 'Gibbs sampler, two variables'), log = h('div', { class: 'mc-log2' });
	const side = h('div', { class: 'mc-col' }, PC.el, log, pc.c);
	root.append(bar(button('One update', () => { ctl.stop(); advance(); draw(); }), h('span', { class: 'mc-hint' }, 'click on the map to choose the start')), h('div', { class: 'mc-row' }, cv.c, side), row(hc));
	const ctl = controls(root, invalidation, { step, reset, done: () => N >= NMAX });
	const V = new View(cv, 10, 10, S, G);
	cv.c.style.cursor = 'crosshair';
	cv.c.onpointerdown = e => {
		const r = cv.c.getBoundingClientRect(), X = (e.clientX - r.left) * cv.w / r.width, Y = (e.clientY - r.top) * cv.h / r.height;
		const q = { y: Math.max(0, Math.min(n - 1, Math.floor((X - 10) / S * n))), z: Math.max(0, Math.min(n - 1, Math.floor((S + 10 - Y) / S * n))) };
		if (G.g[q.z * n + q.y] > 0) { s0 = q; reset(); }
	};
	function reset() { ctl?.stop(); s = { ...s0 }; path = [{ ...s }]; cnt = new Float64Array(K * K); N = 0; inS = 0; est = []; phase = 'y'; last = null; tm.reset(); tnext = 0; draw(); }
	function advance() {
		const at = phase === 'y' ? s.z : s.y, u = U(), k = phase === 'y' ? drawLine(G.R, at * (n + 1), n, u) : drawLine(G.Q, at * (n + 1), n, u);
		last = { phase, at, u, tot: (phase === 'y' ? G.R[at * (n + 1) + n] : G.Q[at * (n + 1) + n]) / n };
		if (k >= 0) s[phase] = k;
		path.push({ ...s }); if (path.length > 200) path.shift();
		if (phase === 'z') { N++; cnt[binOf(s, n, K)]++; if (inSwim(s, n)) inS++; if (record(N, NMAX)) est.push([N, inS / N]); }
		phase = phase === 'y' ? 'z' : 'y';
	}
	function step() {
		const t = tm.ms();
		if (t >= tnext) { const k = N < 5 ? 1 : N < 40 ? 2 : Math.min(800, Math.floor((N - 20) / 4)); for (let i = 0; i < k; i++) advance(); tnext = t + (N < 5 ? 700 : N < 40 ? 110 : 30); }
		draw(); return N < NMAX;
	}
	const f2 = i => ((i + 0.5) / n).toFixed(2);
	function draw() {
		clearCv(cv); const x = cv.x; V.map(); V.frame(); V.swim();
		if (last) last.phase === 'y' ? V.rowLine(last.at, C.purple, 2.2, 0.9) : V.colLine(last.at, C.purple, 2.2, 0.9);
		V.clip(() => V.path(path.slice(-60), C.orange, 1.5, 0.85)); V.dot(s, C.orange, 5);
		haloText(x, `n = ${sep(N)}`, 18, 26, C.ink, 13.5, 600);
		PC.on(...(!last ? [1] : last.phase === 'y' ? [3] : [4]));
		if (!last) log.innerHTML = `start ${col(C.orange, `(y<sub>0</sub>, z<sub>0</sub>) = (${f2(s.y)}, ${f2(s.z)})`)}`;
		else if (last.phase === 'y') log.innerHTML = `line 3: z<sub>n</sub> = ${f2(last.at)} fixed → ${col(C.purple, `Π(y | z) ∝ c(·, ${f2(last.at)}), C(z) = ${last.tot.toFixed(3)}`)} → u = ${last.u.toFixed(2)} → ${col(C.orange, `y<sub>n+1</sub> = ${f2(s.y)}`)}`;
		else log.innerHTML = `line 4: y<sub>n+1</sub> = ${f2(last.at)} fixed → ${col(C.purple, `Π(z | y) ∝ c(${f2(last.at)}, ·), C(y) = ${last.tot.toFixed(3)}`)} → u = ${last.u.toFixed(2)} → ${col(C.orange, `z<sub>n+1</sub> = ${f2(s.z)}`)}`;
		clearCv(pc);
		const isY = !last || last.phase === 'y', at = last ? last.at : s.z, vals = lineVals(G, isY ? 'y' : 'z', at);
		const p = new Plot(pc, { xr: [0, 1], yr: [0, 1], l: 24, r: 8, t: 8, b: 36, xlabel: isY ? 'y' : 'z', xticks: [0, 0.5, 1], yticks: [] });
		profile(p, vals, last ? (isY ? s.y : s.z) : -1, C.purple); p.axes();
		clearCv(hc); const hx = hc.x, v1 = new View(hc, 4, 22, 140, G), v2 = new View(hc, 154, 22, 140, G);
		text(hx, 'histogram of the chain', 4, 9, C.orange, 12.5, 600); text(hx, 'target Π', 154, 9, C.blue, 12.5, 600);
		let m = 0; cnt.forEach(c => (m = Math.max(m, c))); v1.map(false, cnt, m || 1); v1.frame(); v2.map(); v2.frame();
		const q = new Plot(hc, { xr: [1, NMAX], yr: [0, 0.4], xlog: true, l: 352, r: 10, t: 22, b: 36, xlabel: 'n', yticks: [0, 0.1, 0.2, 0.3, 0.4] });
		q.axes(); text(hx, 'estimate of F_A = fraction of states in A', 352, 9, C.orange, 12.5, 600);
		q.clip(() => { q.line([1, NMAX], [G.FS, G.FS], C.blue, 1.6, [6, 4]); q.line(est.map(e => e[0]), est.map(e => e[1]), C.orange, 2); });
		haloText(hx, `F_A = ${G.FS.toFixed(3)}`, q.X(NMAX) - 4, q.Y(G.FS) - 9, C.blue, 11.5, 600, 'right');
	}
	reset();
}

// ===================================================================== shared: density maps on a square [−L, L]²
const heatCache = {};
function heat(x, key, fn, X0, Y0, S, L, m = 140) {
	if (!heatCache[key]) {
		const c = document.createElement('canvas'); c.width = m; c.height = m; const cx = c.getContext('2d'), im = cx.createImageData(m, m), v = new Float64Array(m * m); let mx = 0;
		for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) { const a = fn(-L + (i + 0.5) / m * 2 * L, L - (j + 0.5) / m * 2 * L); v[j * m + i] = a; mx = Math.max(mx, a); }
		for (let k = 0; k < m * m; k++) { const rgb = cmap(Math.pow(v[k] / mx, 0.7)); im.data[4 * k] = rgb[0]; im.data[4 * k + 1] = rgb[1]; im.data[4 * k + 2] = rgb[2]; im.data[4 * k + 3] = 255; }
		cx.putImageData(im, 0, 0); heatCache[key] = c;
	}
	x.imageSmoothingEnabled = true; x.drawImage(heatCache[key], X0, Y0, S, S); x.strokeStyle = '#555'; x.lineWidth = 1; x.strokeRect(X0 - 0.5, Y0 - 0.5, S + 1, S + 1);
}
const sq = (X0, Y0, S, L) => ({ X: v => X0 + (v + L) / (2 * L) * S, Y: v => Y0 + S - (v + L) / (2 * L) * S });

// ===================================================================== Figure: accept–reject for a d-dimensional Gaussian
// target c(x) = exp(−|x|²/2) on ℝᵈ, proposals uniform in the box [−4, 4]ᵈ × [0, 1]; acceptance probability (√(2π)/8)ᵈ
function dimgauss(root, o, invalidation) {
	const cv = canvas(320, 300), pc = canvas(326, 300), A = 4, NP = 3000;
	let d = 1, P = [];
	const read = h('div', { class: 'mc-read' });
	root.append(bar(slider('Dimension d', 1, 60, 1, d, v => { d = v; propose(); draw(); }), button('New proposals', () => { propose(); draw(); })), row(cv, pc), read);
	const pd = k => (Math.sqrt(2 * Math.PI) / (2 * A)) ** k;
	function propose() {
		P = [];
		for (let r = 0; r < NP; r++) { let s2 = 0; const x = []; for (let k = 0; k < d; k++) { const v = (2 * U() - 1) * A; x.push(v); s2 += v * v; } const hh = U(); P.push({ x, r: Math.sqrt(s2), hh, ok: hh <= Math.exp(-s2 / 2) }); }
	}
	function left() {
		const x = cv.x; clearCv(cv);
		const acc = P.filter(p => p.ok).length;
		if (d === 1) {
			const p = new Plot(cv, { xr: [-A, A], yr: [0, 1.08], l: 36, r: 10, t: 30, b: 40, xlabel: 'x', yticks: [0, 1] }); p.axes();
			x.fillStyle = 'rgba(68,119,170,0.10)'; x.fillRect(p.X(-A), p.Y(1), p.X(A) - p.X(-A), p.Y(0) - p.Y(1));
			const xs = Array.from({ length: 200 }, (_, i) => -A + i / 199 * 2 * A); p.line(xs, xs.map(v => Math.exp(-v * v / 2)), C.blue, 2.2);
			P.slice(0, 400).forEach(q => q.ok ? dotAt(x, p.X(q.x[0]), p.Y(q.hh), 2.2, C.orange) : crossAt(x, p.X(q.x[0]), p.Y(q.hh), 2, C.red));
			text(x, 'target c(x) and the box [−4, 4] × [0, 1]', 10, 14, C.ink, 12.5, 600);
		} else if (d === 2) {
			heat(x, 'g2', (a, b) => Math.exp(-(a * a + b * b) / 2), 30, 26, 260, A); const T = sq(30, 26, 260, A);
			P.slice(0, 500).forEach(q => q.ok ? dotAt(x, T.X(q.x[0]), T.Y(q.x[1]), 2.2, C.orange) : crossAt(x, T.X(q.x[0]), T.Y(q.x[1]), 1.8, C.red));
			text(x, 'target c(x₁, x₂), seen from above; box [−4, 4]²', 10, 12, C.ink, 12.5, 600);
		} else {
			const rmax = A * Math.sqrt(d) * 1.05, nb = 40, hp = new Float64Array(nb), ha = new Float64Array(nb);
			P.forEach(q => { const b = Math.min(nb - 1, Math.floor(q.r / rmax * nb)); hp[b]++; if (q.ok) ha[b]++; });
			const dens = r => Math.exp((d - 1) * Math.log(Math.max(r, 1e-9)) - r * r / 2);
			let dm = 0; for (let i = 0; i < 400; i++) dm = Math.max(dm, dens(i / 399 * rmax));
			const hm = Math.max(...hp);
			const p = new Plot(cv, { xr: [0, rmax], yr: [0, 1.3], l: 20, r: 10, t: 30, b: 40, xlabel: 'distance from the centre |x|', yticks: [] }); p.axes();
			for (let b = 0; b < nb; b++) { const X0 = p.X(b / nb * rmax), X1 = p.X((b + 1) / nb * rmax); x.fillStyle = '#c9c9c4'; x.fillRect(X0, p.Y(hp[b] / hm), X1 - X0 - 0.5, p.Y(0) - p.Y(hp[b] / hm)); if (ha[b]) { x.fillStyle = C.orange; x.fillRect(X0, p.Y(ha[b] / hm), X1 - X0 - 0.5, p.Y(0) - p.Y(ha[b] / hm)); } }
			const rs = Array.from({ length: 300 }, (_, i) => i / 299 * rmax); p.line(rs, rs.map(r => dens(r) / dm), C.blue, 2.2);
			text(x, `d = ${d}: distance of the points from the centre`, 10, 12, C.ink, 12.5, 600);
			text(x, 'target', p.l + 6, p.t + 6, C.blue, 12, 700); text(x, 'box proposals', p.l + 60, p.t + 6, '#888', 12, 700); text(x, 'accepted', p.l + 158, p.t + 6, C.orange, 12, 700);
		}
		return acc;
	}
	function right() {
		const x = pc.x; clearCv(pc);
		const D = Array.from({ length: 60 }, (_, i) => i + 1), us = 1e-6;
		const t = { ar: k => 1000 / pd(k) * us, grid: k => 10 ** k * us, gibbs: k => 1000 * k * us };
		const p = new Plot(pc, { xr: [1, 60], yr: [1e-4, 1e30], ylog: true, l: 54, r: 8, t: 30, b: 40, xlabel: 'dimension d', ylabel: 'time in seconds', yticks: [1e-3, 1, 1e5, 1e10, 1e15, 1e20, 1e25, 1e30] });
		p.axes(); text(x, 'time for 1000 samples (1 µs per evaluation)', 8, 12, C.ink, 12.5, 600);
		[[1, '1 second'], [86400, '1 day'], [3.15e7, '1 year'], [4.3e17, 'age of the universe']].forEach(([v, s]) => { p.line([1, 60], [v, v], '#bbb', 1, [4, 3]); text(x, s, p.X(60) - 2, p.Y(v) - 7, '#777', 10.5, 500, 'right'); });
		p.clip(() => { p.line([d, d], [1e-4, 1e30], '#ccc', 1); p.line(D, D.map(t.ar), C.red, 2.2); p.line(D, D.map(t.grid), C.purple, 2.2); p.line(D, D.map(t.gibbs), C.green, 2.2); [['ar', C.red], ['grid', C.purple], ['gibbs', C.green]].forEach(([k, c]) => p.dot(d, t[k](d), c, 4.5)); });
		text(x, 'accept–reject', p.X(44), p.Y(t.ar(44)) + 14, C.red, 12, 700, 'left'); text(x, 'grid, 10 points per axis', p.X(27), p.Y(t.grid(27)), C.purple, 12, 700, 'left');
		text(x, 'Gibbs: d draws per sample', p.X(58), p.Y(t.gibbs(58)) + 14, C.green, 12, 700, 'right');
		return t;
	}
	const tf = s => s < 1 ? fmt(s, 2) + ' s' : s < 60 ? s.toFixed(1) + ' s' : s < 3600 ? fmt(s / 60, 2) + ' min' : s < 86400 ? fmt(s / 3600, 2) + ' h' : s < 3.15e7 ? fmt(s / 86400, 2) + ' days' : fmt(s / 3.15e7, 2) + ' years';
	function draw() {
		const acc = left(), t = right();
		say(read, `<div>d = <b>${d}</b>: acceptance probability p<sub>d</sub> = (√(2π)/8)<sup>d</sup> = <b style="color:${C.red}">${fmt(pd(d), 3)}</b>; accepted here: <b style="color:${C.orange}">${acc}</b> of ${NP} proposals</div>` +
			`<div>1000 samples: accept–reject <b style="color:${C.red}">${tf(t.ar(d))}</b> · grid <b style="color:${C.purple}">${tf(t.grid(d))}</b> · Gibbs <b style="color:${C.green}">${tf(t.gibbs(d))}</b></div>`);
	}
	propose(); draw();
}

// ===================================================================== Figure: a gallery of transition matrices — predict, then check
const PI3 = [0.5, 0.3, 0.2];
const CHAINS = {
	a: [[0.80, 0.12, 0.08], [0.20, 0.70, 0.10], [0.20, 0.15, 0.65]],
	b: [[0.84, 0.12, 0.04], [0.2 / 3, 1 - 0.2 - 0.2 / 3, 0.20], [0.30, 0.10, 0.60]],
	c: [[0.80, 0.10, 0.10], [0.10, 0.80, 0.10], [0.10, 0.10, 0.80]],
	d: [[0.88, 0.12, 0], [0.20, 0.80, 0], [0, 0, 1]],
	e: [[0, 0.6, 0.4], [1, 0, 0], [1, 0, 0]]
};
const SCOL = [C.orange, C.purple, TEAL];
function gallery(root, o, invalidation) {
	const cv = canvas(650, 220);
	let key = 'a', start = 0;
	const tabs = h('div', { class: 'mc-tabs' }, ...Object.keys(CHAINS).map(k => button('Matrix ' + k, () => { key = k; build(); draw(); })));
	root.append(tabs, bar(select('Start', [['0', 'all in x₁'], ['2', 'all in x₃']], '0', v => { start = +v; draw(); })), row(cv));
	const tbl = h('div', { class: 'gal' }); root.append(tbl);
	const r2 = v => (Math.round(v * 1000) / 1000).toString();
	function facts(P) {
		const piP = [0, 1, 2].map(j => PI3.reduce((s, v, i) => s + v * P[i][j], 0));
		const st = piP.every((v, j) => Math.abs(v - PI3[j]) < 1e-9);
		const pairs = [[0, 1], [0, 2], [1, 2]].map(([i, j]) => [i, j, PI3[i] * P[i][j], PI3[j] * P[j][i]]);
		const db = pairs.every(q => Math.abs(q[2] - q[3]) < 1e-9);
		const reach = i => { const seen = new Set([i]), q = [i]; while (q.length) { const a = q.pop(); for (let b = 0; b < 3; b++) if (P[a][b] > 0 && !seen.has(b)) { seen.add(b); q.push(b); } } return seen; };
		const irr = [0, 1, 2].every(i => reach(i).size === 3);
		const aper = P.some((r, i) => r[i] > 0);
		const lim = (() => { let v = [1 / 3, 1 / 3, 1 / 3]; for (let n = 0; n < 2000; n++) v = [0, 1, 2].map(j => v.reduce((s, w, i) => s + w * P[i][j], 0)); return v; })();
		const X = i => `x<sub>${i + 1}</sub>`, p = v => String(+v.toFixed(3));
		const piPcalc = [0, 1, 2].map(j => `(ΠP)<sub>${j + 1}</sub> = ${PI3.map((v, i) => `${v}·${p(P[i][j])}`).join(' + ')} = <b>${p(piP[j])}</b>`).join('<br>');
		return [
			['Π P = Π: started at the target, the chain stays at the target (Π is stationary)', st,
				`${piPcalc}<br>${st ? '= Π = (0.5, 0.3, 0.2)' : `≠ Π = (0.5, 0.3, 0.2). The chain has its own stationary distribution (${lim.map(p).join(', ')}), which is not Π.`}`],
			['Detailed balance: Π(x<sub>i</sub>) P<sub>ij</sub> = Π(x<sub>j</sub>) P<sub>ji</sub> for every pair', db,
				pairs.map(([i, j, a, b]) => `(${i + 1},${j + 1}): ${PI3[i]}·${p(P[i][j])} = ${p(a)} ${Math.abs(a - b) < 1e-9 ? '=' : col(C.red, '≠')} ${PI3[j]}·${p(P[j][i])} = ${p(b)}`).join('<br>')],
			['Irreducible: every state can be reached from every state', irr, irr ? 'yes, all states are connected' : [0, 1, 2].filter(i => reach(i).size < 3).map(i => `from ${X(i)} only {${[...reach(i)].map(X).join(', ')}} can be reached`).join('; ')],
			['Aperiodic: no fixed rhythm of return', aper, aper ? 'a state can stay where it is (P<sub>ii</sub> > 0), so a return after 1 step is possible' : `${X(0)} → {${X(1)}, ${X(2)}} → ${X(0)}: returns only after 2, 4, 6, … steps (period 2)`],
			['The chain reaches the target Π from every start', st && irr && aper, st && irr && aper ? 'Π is stationary and the chain is ergodic' : !st ? 'no: it reaches its own stationary distribution, which is not Π' : !irr ? 'no: where it ends up depends on the start' : 'no: π<sub>n</sub> keeps oscillating']];
	}
	function build() {
		[...tabs.children].forEach(b => b.classList.toggle('on', b.textContent === 'Matrix ' + key));
		const F = facts(CHAINS[key]); tbl.innerHTML = '';
		const rows = F.map(([q, ans, why]) => {
			const s = h('select', {}, h('option', { value: '' }, 'predict …'), h('option', { value: 'yes' }, 'yes'), h('option', { value: 'no' }, 'no'));
			const w = h('div', { class: 'gal-why' }); w.innerHTML = why; w.style.display = 'none';
			const r = h('div', { class: 'gal-row' }, h('div', { class: 'gal-q' }), s, w); r.firstChild.innerHTML = q;
			tbl.append(r); return { r, s, w, ans };
		});
		tbl.append(h('div', { class: 'fill-bar' }, button('Check my predictions', () => rows.forEach(({ r, s, w, ans }) => { w.style.display = 'block'; r.classList.toggle('right', s.value === (ans ? 'yes' : 'no')); r.classList.toggle('wrong', s.value !== (ans ? 'yes' : 'no')); w.dataset.v = ans ? 'yes' : 'no'; }))));
	}
	const NODE = [[130, 52], [52, 180], [208, 180]];
	function draw() {
		const x = cv.x, P = CHAINS[key]; clearCv(cv);
		for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) if (i !== j && P[i][j] > 0) {
			const [x0, y0] = NODE[i], [x1, y1] = NODE[j], dx = x1 - x0, dy = y1 - y0, L = Math.hypot(dx, dy), ux = dx / L, uy = dy / L, nx = -uy, ny = ux;
			const sx = x0 + ux * 26 + nx * 7, sy = y0 + uy * 26 + ny * 7, ex = x1 - ux * 30 + nx * 7, ey = y1 - uy * 30 + ny * 7;
			x.strokeStyle = C.green; x.fillStyle = C.green; x.lineWidth = 1.6; x.beginPath(); x.moveTo(sx, sy); x.lineTo(ex, ey); x.stroke();
			x.beginPath(); x.moveTo(ex + ux * 5, ey + uy * 5); x.lineTo(ex - ux * 5 + nx * 4, ey - uy * 5 + ny * 4); x.lineTo(ex - ux * 5 - nx * 4, ey - uy * 5 - ny * 4); x.closePath(); x.fill();
			const lx = (sx + ex) / 2 + nx * 11, ly = (sy + ey) / 2 + ny * 11;
			x.font = `600 11.5px ${FONT}`; x.textAlign = 'center'; x.textBaseline = 'middle'; x.lineWidth = 3; x.strokeStyle = '#fff'; x.strokeText(r2(P[i][j]), lx, ly); x.fillText(r2(P[i][j]), lx, ly);
		}
		NODE.forEach(([X, Y], i) => {
			x.beginPath(); x.arc(X, Y, 22, 0, 7); x.fillStyle = '#fff'; x.fill(); x.strokeStyle = SCOL[i]; x.lineWidth = 2; x.stroke();
			text(x, `x${'₁₂₃'[i]}`, X, Y, SCOL[i], 14, 700, 'center');
			if (P[i][i] > 0) text(x, `stay ${r2(P[i][i])}`, X, i === 0 ? Y - 32 : Y + 34, GREY, 11, 500, 'center');
		});
		let v = [0, 0, 0]; v[start] = 1; const H = [v];
		for (let n = 0; n < 30; n++) { v = [0, 1, 2].map(j => v.reduce((s, w, i) => s + w * P[i][j], 0)); H.push(v); }
		const p = new Plot(cv, { xr: [0, 30], yr: [0, 1], l: 320, r: 12, t: 26, b: 36, xlabel: 'step n', yticks: [0, 0.5, 1] }); p.axes();
		text(x, 'π_n(x_1), π_n(x_2), π_n(x_3); dashed: Π', 320, 10, C.ink, 12.5, 600);
		p.clip(() => [0, 1, 2].forEach(i => { p.line([0, 30], [PI3[i], PI3[i]], SCOL[i], 1.2, [5, 4]); p.line(H.map((_, n) => n), H.map(w => w[i]), SCOL[i], 2); }));
	}
	build(); draw();
}

// ===================================================================== Figure: a joint table, its margins, and one Gibbs update in steps
// c(y, z) with y = 1..5 (columns) and z = 1..4 (rows, z = 1 at the bottom)
const JT = [[0, 1, 2, 5, 3], [0, 3, 6, 8, 4], [1, 7, 12, 6, 2], [2, 5, 9, 4, 1]];
function jtable(root, o, invalidation) {
	const cv = canvas(650, 330), CS = 46, X0 = 44, Y0 = 34, NY = 5, NZ = 4;
	const rowS = JT.map(r => r.reduce((a, b) => a + b, 0)), colS = [0, 1, 2, 3, 4].map(i => JT.reduce((a, r) => a + r[i], 0)), TOT = rowS.reduce((a, b) => a + b, 0);
	let s, phase, sub, u, umode = 'rand', uval = 0.5, F, NS, ran;
	const us = slider('my u', 0, 0.999, 0.001, uval, v => { uval = v; }, v => v.toFixed(3)); us.style.display = 'none';
	root.append(bar(button('Next step', () => { next(); draw(); }), select('u', [['rand', 'random'], ['mine', 'chosen by me']], umode, v => { umode = v; us.style.display = v === 'mine' ? '' : 'none'; }), us,
		button('Run 5000 sweeps', () => { ran = true; for (let r = 0; r < 5000; r++) { quick('y'); quick('z'); F[s.z * NY + s.y]++; NS++; } draw(); }), button('Reset', () => { reset(); draw(); })), row(cv));
	function reset() { s = { y: 0, z: 3 }; phase = 'y'; sub = -1; F = new Float64Array(NY * NZ); NS = 0; ran = false; }
	const vals = (ph, st) => (ph === 'y' ? JT[st.z] : JT.map(r => r[st.y]));
	function pickK(v, uu) { const t = v.reduce((a, b) => a + b, 0); let k = 0, c = v[0] / t; while (uu >= c && k < v.length - 1) { k++; c += v[k] / t; } return k; }
	function quick(ph) { s[ph] = pickK(vals(ph, s), U()); }
	function next() {
		sub++;
		if (sub === 4) u = umode === 'rand' ? U() : uval;
		if (sub === 5) { s[phase] = pickK(vals(phase, s), u); }
		if (sub === 6) { phase = phase === 'y' ? 'z' : 'y'; sub = 0; }
	}
	const cx = i => X0 + i * CS, cy = j => Y0 + (NZ - 1 - j) * CS;
	function draw() {
		const x = cv.x; clearCv(cv); const isY = phase === 'y', v = vals(phase, s), tot = v.reduce((a, b) => a + b, 0);
		const lineOn = sub >= 0, at = isY ? s.z : s.y;
		let m = 0; JT.flat().forEach(q => (m = Math.max(m, q)));
		for (let j = 0; j < NZ; j++) for (let i = 0; i < NY; i++) {
			const q = JT[j][i], on = lineOn && (isY ? j === at : i === at);
			x.fillStyle = `rgb(${cmap(Math.pow(q / m, 0.8) * (lineOn && !on ? 0.5 : 1))})`; x.fillRect(cx(i), cy(j), CS, CS); x.strokeStyle = '#fff'; x.lineWidth = 2; x.strokeRect(cx(i), cy(j), CS, CS);
			const dark = q / m > 0.55 && !(lineOn && !on);
			if (on && sub >= 3) { text(x, q, cx(i) + CS / 2, cy(j) + 15, dark ? '#fff' : C.ink, 14, 700, 'center'); text(x, (q / tot).toFixed(2), cx(i) + CS / 2, cy(j) + 33, dark ? '#f6d3e6' : C.purple, 12, 700, 'center'); }
			else if (ran) { text(x, q, cx(i) + CS / 2, cy(j) + 14, dark ? '#fff' : C.ink, 13, 700, 'center'); text(x, (F[j * NY + i] / NS).toFixed(3), cx(i) + CS / 2, cy(j) + 29, dark ? '#ffd9b8' : C.orange, 10.5, 700, 'center'); text(x, (q / TOT).toFixed(3), cx(i) + CS / 2, cy(j) + 40, dark ? '#dbe8f6' : C.blue, 10, 600, 'center'); }
			else text(x, q, cx(i) + CS / 2, cy(j) + CS / 2, dark ? '#fff' : C.ink, 15, 700, 'center');
		}
		// margins: row sums on the right, column sums at the bottom
		const MX = cx(NY) + 8, MY = cy(0) + CS + 8;
		text(x, 'row sum', MX + 24, Y0 - 12, GREY, 11, 600, 'center'); text(x, 'sum', X0 - 6, MY + 15, GREY, 11, 600, 'right');
		for (let j = 0; j < NZ; j++) { const on = lineOn && isY && j === at && sub >= 2; text(x, rowS[j], MX + 24, cy(j) + CS / 2, on ? C.purple : '#444', on ? 16 : 13.5, 700, 'center'); if (on) { x.strokeStyle = C.purple; x.lineWidth = 2; x.strokeRect(MX + 2, cy(j) + 4, 44, CS - 8); } }
		for (let i = 0; i < NY; i++) { const on = lineOn && !isY && i === at && sub >= 2; text(x, colS[i], cx(i) + CS / 2, MY + 15, on ? C.purple : '#444', on ? 16 : 13.5, 700, 'center'); if (on) { x.strokeStyle = C.purple; x.lineWidth = 2; x.strokeRect(cx(i) + 4, MY, CS - 8, 30); } }
		text(x, TOT, MX + 24, MY + 15, '#bbb', 13, 700, 'center'); text(x, '= C', MX + 24, MY + 31, '#bbb', 10.5, 600, 'center');
		for (let i = 0; i < NY; i++) text(x, `y=${i + 1}`, cx(i) + CS / 2, Y0 - 12, C.ink, 12, 600, 'center');
		for (let j = 0; j < NZ; j++) text(x, `z=${j + 1}`, X0 - 6, cy(j) + CS / 2, C.ink, 12, 600, 'right');
		if (lineOn && sub >= 1) { x.strokeStyle = C.purple; x.lineWidth = 3; if (isY) x.strokeRect(cx(0), cy(at), NY * CS, CS); else x.strokeRect(cx(at), cy(NZ - 1), CS, NZ * CS); }
		x.strokeStyle = C.orange; x.lineWidth = 4; x.strokeRect(cx(s.y) + 4, cy(s.z) + 4, CS - 8, CS - 8);
		// the steps
		const L = 372, v1 = isY ? 'y' : 'z', v2 = isY ? 'z' : 'y', fx = at + 1, S = [
			[`current state (y, z) = (${s.y + 1}, ${s.z + 1})`, C.orange],
			[`1. update ${v1}: keep ${v2} = ${fx} fixed`, C.ink],
			[`2. joint values c(${isY ? `y, ${fx}` : `${fx}, z`}) = (${v.join(', ')})`, C.purple],
			[`3. sum C(${v2} = ${fx}) = ${tot}  (∝ marginal Π(${v2} = ${fx}))`, C.purple],
			[`4. conditional Π(${v1} | ${v2} = ${fx}) = c / ${tot}`, C.purple],
			[`5. draw u = ${u !== undefined && sub >= 4 ? u.toFixed(3) : '…'}  ⇒  ${v1} = ${sub >= 5 ? s[v1] + 1 : '…'}`, C.orange]];
		if (sub < 0) { text(x, 'Each step of the update is shown separately.', L, 24, C.ink, 12.5, 600); text(x, 'Press “Next step”.', L, 44, C.ink, 12.5); text(x, `current state (y, z) = (${s.y + 1}, ${s.z + 1})`, L, 74, C.orange, 13, 700); }
		else S.forEach(([t, c], k) => { if (k === 0 || k <= sub + 1) text(x, t, L, 22 + k * 24, k === sub + 1 ? c : (k === 0 ? C.orange : '#666'), 12.5, k === sub + 1 ? 700 : 500); });
		if (sub >= 3) {
			const BW = 260, BY = 178; let c0 = 0;
			v.forEach((q, k) => { const w = q / tot * BW; x.fillStyle = sub >= 5 && k === s[v1] ? '#fde0c5' : (k % 2 ? '#efe2ec' : '#f7eff5'); x.fillRect(L + c0, BY, w, 24); x.strokeStyle = '#c9a8bf'; x.lineWidth = 1; x.strokeRect(L + c0, BY, w, 24); if (w > 20) text(x, `${v1}=${k + 1}`, L + c0 + w / 2, BY + 12, C.ink, 11, 600, 'center'); c0 += w; });
			text(x, '0', L, BY + 34, GREY, 10.5, 500, 'center'); text(x, '1', L + BW, BY + 34, GREY, 10.5, 500, 'center');
			text(x, 'cumulative conditional probabilities', L, BY - 10, C.purple, 11, 600);
			if (sub >= 4) { const ux = L + u * BW; x.fillStyle = C.orange; x.beginPath(); x.moveTo(ux, BY - 1); x.lineTo(ux - 6, BY - 11); x.lineTo(ux + 6, BY - 11); x.closePath(); x.fill(); x.strokeStyle = C.orange; x.lineWidth = 2; x.beginPath(); x.moveTo(ux, BY); x.lineTo(ux, BY + 24); x.stroke(); }
		}
		if (ran) { text(x, `after ${sep(NS)} sweeps, in each cell:`, L, 262, C.ink, 12, 600); text(x, 'frequency of the chain', L, 280, C.orange, 11.5, 700); text(x, 'c / C (exact)', L + 150, 280, C.blue, 11.5, 700); }
	}
	reset(); draw();
}

// ===================================================================== Figure: scan orders side by side, on a three-dimensional Gaussian
// Σ: unit variances, corr(x₁, x₂) = 0.9, corr(x₁, x₃) = corr(x₂, x₃) = 0.3. Full and grouped conditionals are Gaussian.
const SIG = [[1, 0.9, 0.3], [0.9, 1, 0.3], [0.3, 0.3, 1]];
function inv(Mx) { const n = Mx.length, A = Mx.map((r, i) => [...r, ...Array.from({ length: n }, (_, j) => +(i === j))]); for (let i = 0; i < n; i++) { const p = A[i][i]; for (let j = 0; j < 2 * n; j++) A[i][j] /= p; for (let k = 0; k < n; k++) if (k !== i) { const f = A[k][i]; for (let j = 0; j < 2 * n; j++) A[k][j] -= f * A[i][j]; } } return A.map(r => r.slice(n)); }
function chol(Mx) { const n = Mx.length, Lm = Mx.map(() => Array(n).fill(0)); for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let s = Mx[i][j]; for (let k = 0; k < j; k++) s -= Lm[i][k] * Lm[j][k]; Lm[i][j] = i === j ? Math.sqrt(s) : s / Lm[j][j]; } return Lm; }
const CG = {};
function condParts(B) {   // gain K and covariance of x_B given the rest (cached per block)
	const id = B.join(','); if (CG[id]) return CG[id];
	const R = [0, 1, 2].filter(k => !B.includes(k)), sBB = B.map(i => B.map(j => SIG[i][j]));
	if (!R.length) return (CG[id] = { R, K: [], S: sBB, L: chol(sBB) });
	const sBR = B.map(i => R.map(j => SIG[i][j])), iRR = inv(R.map(i => R.map(j => SIG[i][j]))), K = sBR.map(r => R.map((_, j) => r.reduce((s, v, l) => s + v * iRR[l][j], 0)));
	const Sg = sBB.map((r, a) => r.map((v, b) => v - K[a].reduce((s, w, l) => s + w * SIG[R[l]][B[b]], 0)));
	return (CG[id] = { R, K, S: Sg, L: chol(Sg) });
}
function condDraw(B, xv) { const q = condParts(B), m = B.map((_, a) => q.R.reduce((s, r, j) => s + q.K[a][j] * xv[r], 0)), z = B.map(() => gauss()); B.forEach((k, a) => { xv[k] = m[a] + q.L[a].reduce((s, v, l) => s + v * z[l], 0); }); return { m, S: q.S }; }
function parseOrder(s) { const out = []; const re = /\(([^)]*)\)|[123]/g; let m; while ((m = re.exec(s))) out.push(m[1] !== undefined ? [...new Set((m[1].match(/[123]/g) || []).map(v => +v - 1))] : [+m[0] - 1]); return out.filter(b => b.length); }
const SUBN = '₁₂₃';
function scans(root, o, invalidation) {
	const W = 158, NSW = 40, X1 = [2.2, -2.2, 0];
	const inp = h('input', { value: '3 (1,2)', size: 10, class: 'mc-in-text' });
	const kinds = [['fixed', 'fixed 1 → 2 → 3', C.orange], ['random', 'random k', TEAL], ['group', 'grouped (1,2) → 3', '#332288'], ['user', 'your order', C.purple]];
	const cvs = kinds.map(() => canvas(W, W)), logs = kinds.map(() => h('div', { class: 'mc-log3' })), heads = kinds.map(([, t, c]) => { const e = h('div', { class: 'mc-head3' }); e.style.color = c; e.textContent = t; return e; });
	const pc = canvas(650, 170);
	inp.addEventListener('keydown', e => e.stopPropagation()); inp.oninput = () => reset();
	root.append(bar(h('label', {}, 'Your order: ', inp), h('span', { class: 'mc-hint' }, 'e.g. 3 1 2, 1 1 2 3, (1,3) 2'), button('One update', () => { ctl.stop(); one(); draw(); })),
		h('div', { class: 'mc-row' }, ...kinds.map((_, i) => h('div', { class: 'mc-col3' }, heads[i], cvs[i].c, logs[i]))), row(pc));
	const ctl = controls(root, invalidation, { step, reset, done: () => CH.every(c => c.sw >= NSW) });
	let CH, tm = timer(), tnext;
	function seq(k) { if (k === 'fixed') return [[0], [1], [2]]; if (k === 'group') return [[0, 1], [2]]; if (k === 'user') return parseOrder(inp.value); return null; }
	function reset() { ctl?.stop(); CH = kinds.map(([k]) => ({ k, x: [...X1], path: [[...X1]], pos: 0, sw: 0, rm: [[0, X1[0]]], last: null, E: Array.from({ length: NE }, () => [...X1]) })); tm.reset(); tnext = 0; draw(); }
	const NE = 200;
	function upd(c) {
		const S = seq(c.k); let B;
		if (c.k === 'random') B = [Math.floor(U() * 3)]; else { if (!S.length) return; B = S[c.pos]; }
		c.last = { B, ...condDraw(B, c.x) }; c.path.push([...c.x]); if (c.path.length > 60) c.path.shift();
		const len = c.k === 'random' ? 3 : S.length; c.pos = (c.pos + 1) % len;
		if (c.pos === 0) {   // one sweep completed: advance the ensemble by one sweep as well
			c.sw++; let m = 0;
			c.E.forEach(e => { if (c.k === 'random') for (let r = 0; r < 3; r++) condDraw([Math.floor(U() * 3)], e); else S.forEach(b => condDraw(b, e)); m += e[0]; });
			c.rm.push([c.sw, m / NE]);
		}
	}
	function one() { CH.forEach(c => { if (c.sw < NSW) upd(c); }); }
	function step() { const t = tm.ms(); if (t >= tnext) { one(); tnext = t + (CH[0].sw < 3 ? 600 : 160); } draw(); return CH.some(c => c.sw < NSW); }
	const f = v => (v >= 0 ? ' ' : '') + v.toFixed(2);
	function draw() {
		const L = 3.5;
		kinds.forEach(([k, , c], i) => {
			const cv = cvs[i], x = cv.x, C_ = CH[i]; clearCv(cv);
			heat(x, 'sc', (a, b) => Math.exp(-(a * a - 1.8 * a * b + b * b) / (2 * 0.19)), 1, 1, W - 2, L); const T = sq(1, 1, W - 2, L);
			x.strokeStyle = c; x.lineWidth = 1.4; x.globalAlpha = 0.85; x.beginPath(); C_.path.forEach(q => x.lineTo(T.X(q[0]), T.Y(q[1]))); x.stroke(); x.globalAlpha = 1;
			dotAt(x, T.X(C_.x[0]), T.Y(C_.x[1]), 4, c); text(x, 'x₁ →', W - 34, W - 10, '#555', 10.5, 600); text(x, 'x₂ ↑', 6, 12, '#555', 10.5, 600);
			const S = seq(k), last = C_.last;
			let html = `x = (${C_.x.map(v => v.toFixed(2)).join(', ')})<br>`;
			if (k === 'user' && !S.length) html = col(C.red, 'type an order');
			else if (last) {
				const nm = last.B.map(b => 'x' + SUBN[b]).join(', ');
				html += last.B.length === 1 ? `<b style="color:${c}">x${SUBN[last.B[0]]}</b> ∼ N(${last.m[0].toFixed(2)}, ${last.S[0][0].toFixed(2)})` : `<b style="color:${c}">(${nm})</b> ∼ N(${'('}${last.m.map(v => v.toFixed(2)).join(', ')}), Σ)`;
			} else html += 'start';
			if (k === 'user' && S.length) { const used = new Set(S.flat()); const miss = [0, 1, 2].filter(v => !used.has(v)); if (miss.length) html += `<br>${col(C.red, `x${miss.map(v => SUBN[v]).join(', x')} never updated`)}`; }
			logs[i].innerHTML = html;
		});
		clearCv(pc);
		const p = new Plot(pc, { xr: [0, 40], yr: [-2.2, 2.4], l: 46, r: 10, t: 24, b: 36, xlabel: 'sweeps (one pass through the order)', ylabel: 'mean of x₁', yticks: [-2, -1, 0, 1, 2] });
		p.axes(); text(pc.x, `Mean of x₁ over ${NE} chains, all started at (2.2, −2.2, 0); target 0: which order converges fastest?`, p.l, 10, C.ink, 12.5, 600);
		p.clip(() => { p.line([0, 40], [0, 0], C.blue, 1.4, [5, 4]); CH.forEach((c, i) => p.line(c.rm.map(r => r[0]), c.rm.map(r => r[1]), kinds[i][2], 1.8)); });
	}
	reset();
}

// ===================================================================== Figure: when the Gibbs sampler is slow — correlation and separated peaks
function limits(root, o, invalidation) {
	const S = 300, NMAX = 2000, L = 4;
	const cv = canvas(320, 320), pc = canvas(326, 320);
	let tab = 'rho', rho = 0.95, sd = 0.4, x, path, N, H, tm = timer();
	const TABS = [['rho', '(a) correlated variables'], ['two', '(b) two separated peaks']];
	const tabs = h('div', { class: 'mc-tabs' }, ...TABS.map(([k, t]) => button(t, () => { tab = k; setup(); reset(); })));
	const ctl_ = h('div');
	root.append(tabs, ctl_, row(cv, pc));
	const ctl = controls(root, invalidation, { step, reset, done: () => N >= NMAX });
	function setup() {
		[...tabs.children].forEach((b, i) => b.classList.toggle('on', TABS[i][0] === tab));
		ctl_.innerHTML = '';
		ctl_.append(bar(tab === 'rho' ? slider('Correlation ρ', 0, 0.995, 0.005, rho, v => { rho = v; reset(); }, v => v.toFixed(3)) : slider('Width σ of each peak', 0.3, 1.2, 0.05, sd, v => { sd = v; reset(); }, v => v.toFixed(2))));
	}
	const M = 2;   // peaks at (−M, −M) and (M, M)
	function draw1(k, other) {   // one conditional draw of coordinate k given the other coordinate
		if (tab === 'rho') return rho * other + Math.sqrt(1 - rho * rho) * gauss();
		const w1 = Math.exp(-((other + M) ** 2) / (2 * sd * sd)), w2 = Math.exp(-((other - M) ** 2) / (2 * sd * sd));
		return (U() * (w1 + w2) < w1 ? -M : M) + sd * gauss();
	}
	function reset() { ctl?.stop(); x = tab === 'rho' ? [-2.4, -2.4] : [-M, -M]; path = [[...x]]; N = 0; H = new Float64Array(40); tm.reset(); draw(); }
	function step() {
		const t = tm.ms() / 1000, want = Math.min(NMAX, Math.floor(t < 3 ? t * 8 : 24 + (t - 3) ** 2 * 60));
		while (N < want) {
			x[0] = draw1(0, x[1]); path.push([...x]); x[1] = draw1(1, x[0]); path.push([...x]); if (path.length > 120) path.splice(0, 2);
			N++; const b = Math.floor((x[0] + L) / (2 * L) * 40); if (b >= 0 && b < 40) H[b]++;
		}
		draw(); return N < NMAX;
	}
	function draw() {
		const c = cv.x; clearCv(cv);
		const key = tab === 'rho' ? 'r' + rho : 't' + sd;
		heat(c, key, tab === 'rho' ? (a, b) => Math.exp(-(a * a - 2 * rho * a * b + b * b) / (2 * (1 - rho * rho))) : (a, b) => Math.exp(-((a + M) ** 2 + (b + M) ** 2) / (2 * sd * sd)) + Math.exp(-((a - M) ** 2 + (b - M) ** 2) / (2 * sd * sd)), 10, 10, S, L);
		const T = sq(10, 10, S, L);
		c.strokeStyle = C.orange; c.lineWidth = 1.4; c.beginPath(); path.forEach(q => c.lineTo(T.X(q[0]), T.Y(q[1]))); c.stroke(); dotAt(c, T.X(x[0]), T.Y(x[1]), 5, C.orange);
		haloText(c, `${sep(N)} sweeps`, 18, 26, C.ink, 13.5, 600); text(c, 'x₁ →', 284, 300, '#555', 11, 600);
		clearCv(pc); pc.c.style.display = tab === 'rho' ? '' : 'none';
		if (tab !== 'rho') return;
		const p = new Plot(pc, { xr: [-L, L], yr: [0, 0.5], l: 30, r: 10, t: 34, b: 44, xlabel: 'x₁', yticks: [] }); p.axes();
		text(pc.x, 'Histogram of x₁ against the target N(0, 1)', 8, 14, C.ink, 12.5, 600);
		const bw = 2 * L / 40; if (N) H.forEach((v, b) => { const hh = v / N / bw; pc.x.fillStyle = 'rgba(238,119,51,0.55)'; pc.x.fillRect(p.X(-L + b * bw), p.Y(hh), p.X(bw) - p.X(0) - 0.5, p.Y(0) - p.Y(hh)); });
		const xs = Array.from({ length: 200 }, (_, i) => -L + i / 199 * 2 * L); p.clip(() => p.line(xs, xs.map(v => Math.exp(-v * v / 2) / Math.sqrt(2 * Math.PI)), C.blue, 2));
	}
	setup(); reset();
}

return { spill, dimgauss, idea, gallery, jtable, transect, gibbs, scans, limits };
})();
"""
end;

# ╔═╡ 917f1d0a-373e-50da-b7c6-e60569b6714c
mc_library()

# ╔═╡ c1a64cdc-c979-53f6-ad35-39ff130058ba
widget("spill"; caption = md"**Figure 1.** *Tabs 1–3:* click to evaluate ``c`` at a point or along a line. *Tab 4:* accept–reject (Tutorial 02). A proposal is a point ``(y, z)`` drawn uniformly on the support together with a height ``h = u\mu``, ``u \sim \mathcal{U}(0, 1)``. It is accepted if it lies under the surface, ``h \le c(y, z)``.")

# ╔═╡ 8835b442-9215-51d2-8513-b8d66293de23
widget("dimgauss"; caption = md"**Figure 2.** Left, for ``d = 1`` and ``2``: the target ``c(x)`` and the accept–reject proposals (orange: accepted, red: rejected). For ``d \ge 3`` the target can no longer be drawn, so instead **distance from the centre** ``\|x\|`` is represented: grey, the proposals (uniform in the box); blue, points from the target; orange, the accepted proposals. As ``d`` grows, the proposals lie ever further out than the target, and almost none is accepted. Right: time for 1000 samples.")

# ╔═╡ cf7e7804-bba2-5a74-b002-803bd304d1e0
widget("idea"; caption = md"**Figure 4.** One chain moves by the chosen rule. Right: the fraction of its states that lie in ``A``; dashed: the true ``F_A``. Change the rule and the start.")

# ╔═╡ de845f8e-5df4-55fb-9036-1825667c1720
widget("gallery"; caption = md"**Figure 5.** Five transition matrices. Left: transition diagram (green: ``P_{ij}``). Right: the distribution ``\pi_n`` of the chain after ``n`` steps from the chosen start; dashed: the target ``\Pi``. Below: predict each property, then *Check my predictions* shows the calculation.")

# ╔═╡ 54ea6b55-0e79-55c9-8223-a01af7009b20
widget("jtable"; caption = md"**Figure 6.** Unnormalised joint weights ``c(y, z)`` with row sums ``C(z)`` and column sums ``C(y)``, which are proportional to the marginals. *Next step* performs one update in five steps. *Run 5000 sweeps* compares the chain with ``c/C``.")

# ╔═╡ 0ea8b059-6954-5104-b8ff-8a12b5e1bbe8
widget("transect"; caption = md"**Figure 7.** One conditional draw. Choose the conditional, the value of the fixed variable, and ``u``. Top: ``c`` at fixed ``z``, with area ``C(z)``. Bottom: the conditional distribution function; the new ``y`` is where it reaches ``u``.")

# ╔═╡ 130ddb57-0dc3-5c26-b1bc-6b9261754ea2
widget("gibbs"; caption = md"**Figure 8.** Click on the map to choose the start, then *One update*: the active pseudocode line, the conditional (purple) and the drawn value (orange) are shown. ▶ runs the chain: its histogram approaches ``\Pi`` and its average approaches ``F_A``.")

# ╔═╡ b3de0ed4-a81e-507d-9cb5-0a0f0b7cea57
widget("scans"; caption = md"**Figure 9.** Four scans, each from the same start. Panels: the ``(x_1, x_2)`` plane with the last states; below, the current state and the last conditional draw. Type your own order (`3 1 2`, `1 1 2 3`, `(1,3) 2` …). Bottom: mean of ``x_1`` over 200 chains per scan.")

# ╔═╡ 34d669a8-b9f0-5887-ad94-cb570c64ca0b
widget("limits"; caption = md"**Figure 10.** (a) Bivariate Gaussian with correlation ``\rho``: the conditional ``x_1 \mid x_2 \sim \mathcal{N}(\rho x_2, 1 - \rho^2)`` becomes narrow as ``\rho \to 1``. Right: histogram of ``x_1`` against the target. (b) Two separated peaks of width ``\sigma``.")

# ╔═╡ f99368b9-b06c-5758-832f-e29cb0c1c755
# Questions: multiple choice, numeric answer, hidden answer, fill-in, true/false, and the check of a code task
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

# ╔═╡ ae05afc4-a2a9-5115-8780-6fded103f2dd
mcq(md"Which quantity is available?",
	md"``\Pi(y, z)`` at any point." => md"No: ``\Pi = c/C`` needs ``C``.",
	md"``c(y, z)``, i.e. ``\Pi`` up to the factor ``1/C``." => md"Correct: this is the setting of MCMC.",
	md"The normalising constant ``C``." => md"No: ``C`` requires ``c`` everywhere.";
	correct = 2, head = "Question 1.1")

# ╔═╡ f7ef23f4-dccc-5463-a359-8240848eea29
written(md"Tab 4: set ``\mu = 0.6``, press *Propose 2000*, and look at the 3D view. Repeat with ``\mu = 3``. What goes wrong in each case?",
	md"``\mu = 0.6 < \max c``: the bound ``\mu`` cuts off the peak (red). Points under the peak are accepted with probability 1 instead of ``c/\mu``: the samples are wrong. ``\mu = 3``: the samples are correct, but most proposals lie above the surface and are rejected. The ideal bound ``\mu = \max c`` requires knowing ``c`` everywhere."; head = "Task 1.2")

# ╔═╡ 5f08b226-c9a2-5e32-a296-4eed87aa2d05
tfq(md"Decide.",
	md"MCMC is the right tool for exponential waiting times." => (false, md"Inversion gives independent samples at negligible cost."),
	md"MCMC needs the normalising constant ``C``." => (false, md"Only values of ``c`` (or ratios and conditionals of ``c``) are used."),
	md"MCMC samples can be used to estimate ``C``." => (false, md"The samples follow ``c/C``; ``C`` cancels and cannot be recovered from them."),
	md"In ``d = 50`` dimensions, accept–reject with a box is hopeless." => (true, md"``p_{50} \approx 0.31^{50} \approx 10^{-25}``."); head = "Question 2.1")

# ╔═╡ a981fc07-98e4-550d-92dc-530a66865a61
mcq(md"With which rule are the states of the chain, in the long run, distributed as the target ``\Pi``?",
	md"Go to the maximum of ``c`` on the line." => md"No: the chain stops at a local maximum; this is optimisation, not sampling.",
	md"Go to a uniform point of the line." => md"No: the states cover the support evenly; the estimate converges to a wrong value.",
	md"Draw the new value in proportion to ``c`` on the line." => md"Correct: this is the Gibbs sampler (Section 5).";
	correct = 3, head = "Question 3.1")

# ╔═╡ d14f8861-9e8c-5d6e-b827-9c392c9c943f
tfq(md"About Figure 4 with the correct rule:",
	md"The first states depend on the start." => (true, md"The distribution of the ``n``-th state approaches ``\Pi`` only as ``n`` grows."),
	md"Successive states of one chain are independent." => (false, md"Each state starts from the previous one: they are correlated."),
	md"From either start, the fraction of states in ``A`` approaches ``F_A``." => (true, md"The chain forgets its start; only the first states depend on it."); head = "Question 3.2")

# ╔═╡ 8714427d-4f51-5ad0-8418-d29e3b073c8f
numq(md"Compute the marginal ``\Pi(z = 3)`` (the total ``C = 81`` may be used here).", 28 / 81; rtol = 0.005,
	why = md"Row sum ``C(z{=}3) = 1 + 7 + 12 + 6 + 2 = 28``, so ``\Pi(z{=}3) = 28/81 \approx 0.346``.", head = "Question 5.1")

# ╔═╡ c056a7da-eeb5-5a6f-9619-dfb56a319842
numq(md"Compute the conditional ``\Pi(y = 3 \mid z = 3)``.", 12 / 28; rtol = 0.005,
	why = md"``12/28 \approx 0.429``.", head = "Question 5.2")

# ╔═╡ 26e254ba-a4b6-50da-8d54-5c41649e4b7d
numq(md"The state is ``(y, z) = (2, 3)``. The ``y``-update uses ``u = 0.50``, then the ``z``-update uses ``u = 0.30``. Give the new ``z``.", 3; rtol = 0.001,
	why = md"Row ``z = 3``: cumulative ``(1, 8, 20, 26, 28)/28 = (0.04, 0.29, 0.71, …)`` ⇒ ``y = 3``. Column ``y = 3``: ``(2, 6, 12, 9)/29``, cumulative ``(0.07, 0.28, 0.69, 1)`` ⇒ ``z = 3``.", head = "Question 5.3")

# ╔═╡ de5f7c30-3d16-50f3-9a5c-6eb0e35e1e30
fillin(md"Complete the general Gibbs sampler for two variables.", [
	"choose (y₀, z₀) with Π(y₀, z₀) > 0",
	"for n = 0, 1, …, N − 1",
	"    draw yₙ₊₁ ∼ Π(y | {{yₙ¦*zₙ¦zₙ₊₁}})",
	"    draw zₙ₊₁ ∼ Π(z | {{yₙ¦*yₙ₊₁¦zₙ}})",
	"return (1/N) Σ f(yₙ, zₙ) ≈ {{max f¦*E_Π[f]¦C}}"]; title = "Gibbs sampler", head = "Task 5.4")

# ╔═╡ 936aba6f-32b7-5e71-b3c7-171bdad94105
tfq(md"About the Gibbs sampler:",
	md"It needs the normalising constant ``C``." => (false, md"Only the normalising constants of the conditionals, ``C(z)`` and ``C(y)``, appear."),
	md"Some draws are rejected." => (false, md"Every draw is accepted."),
	md"It needs a way to sample every conditional distribution." => (true, md"This is its key requirement. With only point values of ``c``, use Metropolis–Hastings (Tutorial 07)."),
	md"Its kernel for the order ``y`` then ``z`` is ``P(\hat y, \hat z \mid y, z) = \Pi(\hat z \mid \hat y)\,\Pi(\hat y \mid z)``." => (true, md"Eq. 6.7."); head = "Question 5.5")

# ╔═╡ f487d26d-355f-5c46-affe-808a680a8267
written(md"Run Figure 9. (a) Why does the fixed scan converge slowly? (b) Why is the grouped scan fast? (c) Type `1 2`. What happens, and which condition of Section 4 fails? (3 sentences)",
	md"(a) The target lies in a narrow diagonal strip. A single update moves only horizontally (``x_1``) or vertically (``x_2``), and such a move stays inside the strip only for a short distance. The chain therefore creeps along the strip in small steps. (b) The grouped update draws ``(x_1, x_2)`` together, so it can jump anywhere along the strip in one step. (c) ``x_3`` is never updated and keeps its start value ``0``: the chain samples ``\Pi(x_1, x_2 \mid x_3 = 0)`` instead of ``\Pi``, i.e. it is not irreducible.",
head = "Task 6.1")

# ╔═╡ df2e9f1d-3cd7-5880-b5db-db345c3d7996
tfq(md"About `random_scan_step` (see code 6.2 above):",
	md"One call draws from exactly one conditional." => (true, md"Either ``y`` or ``z`` is updated, never both."),
	md"After two calls, both variables have certainly been updated." => (false, md"With probability 1/2 the same variable is chosen twice."),
	md"Its stationary distribution is ``\Pi``." => (true, md"Each update is a Gibbs update, which leaves ``\Pi`` unchanged.");
	head = "Question 6.3")

# ╔═╡ 7f64ab37-5d33-55b3-b442-1aa9b3e90c32
written(md"In Figure 10(b) with ``\sigma = 0.4``, the chain remains in the peak where it starts. Why does the Gibbs sampler not reach the other peak? (2–3 sentences)",
	md"Each Gibbs update changes one coordinate only, so the chain moves parallel to the axes. To pass from one peak to the other, it would have to visit states between the peaks, where ``c`` is practically zero; the conditional distribution assigns such states a negligible probability. The chain is therefore irreducible in principle, but not in practice. Running several chains from different starting points reveals the problem (Tutorial 08).";
	head = "Task 7.1")

# ╔═╡ 64113a85-1871-5430-8851-cd2b22ebda5b
written(md"Define detailed balance and show that it implies stationarity of ``\Pi``.",
	md"``P_{ij}\Pi(x_i) = P_{ji}\Pi(x_j)`` for all ``i, j``. Summing over ``i``: ``\sum_i P_{ij}\Pi(x_i) = \Pi(x_j)\sum_i P_{ji} = \Pi(x_j)``, which is Eq. 6.2."; head = "Practice question 1")

# ╔═╡ df111bde-6450-5108-8e08-cf3937fed257
written(md"Why do MCMC algorithms use detailed balance instead of checking ``\Pi P = \Pi`` directly? (2 sentences)",
	md"``\Pi P = \Pi`` sums over all states and needs the normalised ``\Pi``; in high or continuous dimension this is impossible. Detailed balance involves two states at a time and only the ratio ``c(x_j)/c(x_i)``, so ``P`` can be designed locally without ``C``."; head = "Practice question 2")

# ╔═╡ 04a8a8c2-cba7-592b-acdf-1e03bfe7683a
written(md"Which three properties must a Markov chain have so that it converges to ``\Pi`` from every start? One sentence each.",
	md"Stationarity: ``\Pi P = \Pi``. Irreducibility: every state reachable from every state. Aperiodicity: no periodic oscillation. Irreducible + aperiodic = ergodic: unique limiting distribution."; head = "Practice question 3")

# ╔═╡ 6261d822-695f-5e1e-bfa0-83b62f3ea9cd
written(md"Is detailed balance necessary for ``\Pi`` to be stationary? Give an example.",
	md"No. Matrix b of Figure 5: the flows circulate ``x_1 \to x_2 \to x_3 \to x_1``; every state has inflow = outflow, but the flows of a pair differ."; head = "Practice question 4")

# ╔═╡ 0d908af7-0f8b-540b-87c2-3d4fda71ed24
numq(md"``\Pi = (0.5, 0.25, 0.25)``, detailed balance, ``P_{13} = 0.2``. Compute ``P_{31}``.", 0.4; rtol = 0.001,
	why = md"``P_{31} = 0.2 \cdot 0.5/0.25 = 0.4``.", head = "Practice question 5")

# ╔═╡ f579deb1-7b0a-53e6-a2e4-14a0c1d008f9
numq(md"``\Pi = (0.5, 0.3, 0.2)`` and ``P = \begin{pmatrix} 0.7 & 0.2 & 0.1 \\ 0.3 & 0.6 & 0.1 \\ 0.2 & 0.3 & 0.5 \end{pmatrix}``. Compute ``(\Pi P)_3``. Is ``\Pi`` stationary?", 0.18; rtol = 0.001,
	why = md"``0.5 \cdot 0.1 + 0.3 \cdot 0.1 + 0.2 \cdot 0.5 = 0.18 \ne 0.2``: not stationary.", head = "Practice question 6")

# ╔═╡ 25419e2c-b9f0-5376-92c3-d7db9949ce89
written(md"Write pseudocode for a random-scan Gibbs sampler with ``K`` variables.",
	md"""
	```
	choose x with Π(x) > 0
	for n = 1, …, N
	    draw k uniformly from {1, …, K}
	    draw x_k ∼ Π(x_k | x₋ₖ)
	    record x
	```"""; head = "Practice question 7")

# ╔═╡ 68f6fbbe-8e37-52de-9d05-3b760a3c0a24
mcq(md"Which statement about the Gibbs sampler is **false**?",
	md"Every draw is accepted." => md"This statement is true.",
	md"The Gibbs sampler can be used when the conditional distributions cannot be sampled." => md"Correct: this statement is false. Sampling every conditional is the key requirement of the Gibbs sampler.",
	md"Grouping correlated variables can speed up convergence." => md"This statement is true.",
	md"Every variable must be updated." => md"This statement is true.";
	correct = 2, head = "Practice question 8")

# ╔═╡ b079f6f7-798f-5dce-8b48-2778aadd5ac9
# Code tasks: a helper used in Code 6.2 and the check of Code 4.1
begin
	# an index k drawn with probability w[k] / sum(w), by inversion on the cumulative sums
	sample_index(w, rng) = findfirst(>(rand(rng) * sum(w)), cumsum(w))

	# matrix a satisfies detailed balance for Π = (0.5, 0.3, 0.2); matrix b does not
	function check_db(detailed_balance)
		Π = [0.5, 0.3, 0.2]
		Pa = [0.80 0.12 0.08; 0.20 0.70 0.10; 0.20 0.15 0.65]
		Pb = [0.84 0.12 0.04; 0.2/3 1-0.2-0.2/3 0.20; 0.30 0.10 0.60]
		r = tryrun(() -> (detailed_balance(Pa, Π), detailed_balance(Pb, Π)))
		r isa Tuple || return check(r, false, md"", md"")
		check(r, r == (true, false), md"Matrix a: `true`, matrix b: `false`, as expected.",
			Markdown.parse("Matrix a gives `$(r[1])` (expected `true`), matrix b gives `$(r[2])` (expected `false`)."),
			hint = md"Compare with Eq. (2): which probability multiplies ``P_{ji}``?")
	end
end;

# ╔═╡ 170b3211-f727-5bf1-aa1e-4408c5518c2d
check_db(detailed_balance)

# ╔═╡ 0d8a90e7-e0f0-4f69-a94e-119b0ab9b931
function random_scan_step(c, i, j, rng)
	if rand(rng) < 0.5
		i = sample_index(c[:, j], rng)
	else
		j = sample_index(c[i, :], rng)
	end
	return (i, j)
end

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
# ╟─f9f1d1de-3431-5370-a009-09b772a688b6
# ╟─43e7ceba-7a2c-5594-8ce9-bbbdcbc95bc6
# ╟─917f1d0a-373e-50da-b7c6-e60569b6714c
# ╟─f27ebce8-753d-5006-ac33-0499ad233396
# ╟─c1a64cdc-c979-53f6-ad35-39ff130058ba
# ╟─ae05afc4-a2a9-5115-8780-6fded103f2dd
# ╟─f7ef23f4-dccc-5463-a359-8240848eea29
# ╟─e9a8f2ac-6a2d-5e9c-82fa-047baed99ed5
# ╟─8835b442-9215-51d2-8513-b8d66293de23
# ╟─86e09abc-4ef4-5804-b0a1-5c5b584787b1
# ╟─5f08b226-c9a2-5e32-a296-4eed87aa2d05
# ╟─ac7496a9-27fd-545e-a6b0-2b833865ec6b
# ╟─da16cb4d-9a3e-5167-978f-38c0dc73793f
# ╟─55b633b6-094f-5c91-aac3-c7320a564861
# ╟─cf7e7804-bba2-5a74-b002-803bd304d1e0
# ╟─a981fc07-98e4-550d-92dc-530a66865a61
# ╟─d14f8861-9e8c-5d6e-b827-9c392c9c943f
# ╟─99348f95-8253-5d1f-a9be-4398209cbed6
# ╟─de845f8e-5df4-55fb-9036-1825667c1720
# ╟─1d5fbf57-86ff-5442-982a-d6678aa4bf3e
# ╠═52364570-497e-5f59-8c27-c2a9c4a13996
# ╟─170b3211-f727-5bf1-aa1e-4408c5518c2d
# ╟─d5c4daa0-a865-5efa-b5f7-bdf8e657e539
# ╟─54ea6b55-0e79-55c9-8223-a01af7009b20
# ╟─8714427d-4f51-5ad0-8418-d29e3b073c8f
# ╟─c056a7da-eeb5-5a6f-9619-dfb56a319842
# ╟─26e254ba-a4b6-50da-8d54-5c41649e4b7d
# ╟─4086496a-dc28-5c88-bdb0-3fab3019126c
# ╟─0ea8b059-6954-5104-b8ff-8a12b5e1bbe8
# ╟─de5f7c30-3d16-50f3-9a5c-6eb0e35e1e30
# ╟─130ddb57-0dc3-5c26-b1bc-6b9261754ea2
# ╟─936aba6f-32b7-5e71-b3c7-171bdad94105
# ╟─a61189d9-2f0c-5fc4-b93c-a4bc20cdb7dc
# ╟─b3de0ed4-a81e-507d-9cb5-0a0f0b7cea57
# ╟─13a24114-8e4d-4e9a-bf94-4717aa67383d
# ╟─f487d26d-355f-5c46-affe-808a680a8267
# ╟─1a19a604-908d-4512-9636-b42fdc365ea0
# ╠═0d8a90e7-e0f0-4f69-a94e-119b0ab9b931
# ╟─df2e9f1d-3cd7-5880-b5db-db345c3d7996
# ╟─636e8b24-8bf9-53db-875a-9fd2194df302
# ╟─34d669a8-b9f0-5887-ad94-cb570c64ca0b
# ╟─7f64ab37-5d33-55b3-b442-1aa9b3e90c32
# ╟─10c1947e-1192-5d1b-8fcd-509209258a17
# ╟─29b40871-7c38-5b8d-8666-544b3dfa5769
# ╟─64113a85-1871-5430-8851-cd2b22ebda5b
# ╟─df111bde-6450-5108-8e08-cf3937fed257
# ╟─04a8a8c2-cba7-592b-acdf-1e03bfe7683a
# ╟─6261d822-695f-5e1e-bfa0-83b62f3ea9cd
# ╟─0d908af7-0f8b-540b-87c2-3d4fda71ed24
# ╟─f579deb1-7b0a-53e6-a2e4-14a0c1d008f9
# ╟─25419e2c-b9f0-5376-92c3-d7db9949ce89
# ╟─68f6fbbe-8e37-52de-9d05-3b760a3c0a24
# ╟─63e1631c-62b7-5b02-9e1e-f0498a1a3655
# ╟─ce638dbc-ff13-5299-843f-b155eaa7ff49
# ╟─5b8c67e3-eefb-5f92-b487-f9f569e01ef0
# ╟─1785d752-7f7f-56b7-adb4-84b1feaebae4
# ╟─ef7cdee5-2c1a-5f24-b847-05f47494d311
# ╟─f99368b9-b06c-5758-832f-e29cb0c1c755
# ╟─b079f6f7-798f-5dce-8b48-2778aadd5ac9
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
