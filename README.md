# Order-flow clustering is same-side, millisecond-scale, and far from critical — at that scale

**Question:** when BTC/EUR trades cluster in time, is it buys triggering buys and sells triggering sells (same-side excitation), or buys triggering sells and vice versa (cross-excitation)? And at what timescale does the clustering live? This matters for the "unified theory of order flow" research programme, which models signed order flow with Hawkes processes and predicts near-critical, long-memory behaviour.

**Answer (validated result, October 2026):** at the timescale a single-exponential kernel can see, clustering is overwhelmingly same-side and very fast. Fitting a bivariate Hawkes process to **536,149 aggressor-signed events**:

- **Same-side branching ≈ 0.49 (buy→buy) and 0.43 (sell→sell); cross-branching ≈ 0.004–0.005** — same-side excitation is roughly **100× cross-excitation**. Within milliseconds, buys and sells behave almost like two separate processes.
- **Memory is ~2.4 ms** (β ≈ 413/s, half-life ≈ 1.7 ms). All the clustering this model finds is at the millisecond scale.
- **Spectral radius 0.49** — stable and far from critical *at this scale*, even though the parameterisation allowed near-criticality (row sums up to ~0.9999) and the optimiser did not choose it.
- **Out of sample**, the model beats a Poisson baseline by **3.4 nats/event**, and beats an oracle Poisson given the test-period rates by 3.3 nats/event — the gain is clustering, not the average rate.
- **But the diagnostics reject the model as a complete description** (time-rescaling QQ plots, mean z ≈ 0.8, a plateau at exactly 1 − exp(−branching ratio)). A single memory timescale and a constant baseline are too restrictive. I treat that rejection as a result, not an embarrassment: it tells me where the model class breaks.

**Ongoing extension (preliminary, not yet a result):** a newer notebook (`bivariate_hawkes_process_v5.ipynb`) extends this to 3 months / 1.96M events with per-source decay rates, a K=3 sum-of-exponentials kernel, and an hourly baseline. Its slowest kernel (~84 s timescale) *suggests* cross-excitation may emerge at minute scale (sell→buy branching ~0.20 in that fit) — which would qualify the headline above by timescale. **That fit did not converge** (all starts hit the iteration cap with large gradient norms and boundary saturation), so I do not quote its numbers as findings yet. Details and status below.

> **Status:** October single-kernel study = canonical, validated. v5 multi-kernel study = work in progress, unconverged. This README keeps the two clearly separated.

---

## Key findings (canonical: October 2026, single-exponential kernel)

Data: Binance spot BTCEUR trades, 2026-10-01 to 2026-10-31, 685,061 raw prints → 536,149 events after merging prints on (timestamp, side). Signing: `is_buyer_maker == True` means the buyer was resting, so the aggressor was a seller.

**Full-month fit** (shared β, constant baseline, MLE via L-BFGS-B with autograd gradients, 6–12 starts):

| Parameter | Value |
|---|---|
| μ_buy, μ_sell | 0.0480, 0.0591 /s |
| α_bb, α_bs | 202.64, 1.954 /s |
| α_sb, α_ss | 1.705, 178.40 /s |
| β | 412.68 /s (time constant 2.4 ms) |
| Negative log-likelihood | 105,303.24 |

**Branching matrix** `[[bb, bs], [sb, ss]]` (rows = target, columns = source; entry = expected type-i events triggered by one type-j event):

```text
[[0.4910, 0.0047],
 [0.0041, 0.4323]]          spectral radius = 0.4914
```

- Same:cross ratio ≈ **104:1** both directions; same-side is ~98–99% of total excitation. (In the unified-theory notation this ratio corresponds to a very high κ ≈ 0.98, but that paper defines κ assuming the sum channel is critical; here the sum is ≈0.49, so only the ratio is comparable.)
- Mean cluster size 1/(1 − B_ii): 1.96 (buy), 1.76 (sell).
- **Window stability:** refitting on the first 21 days moves same-side entries ~10% and β ~15%, but cross entries move 2–4× (0.0011–0.0020). So the defensible claim is "cross-excitation is ~two orders of magnitude smaller than same-side," not a precise cross value. **No standard errors yet** — see Limitations.

**Out of sample** (train 21 days / 314,031 events, test 10 days / 222,118 events, state carried across the cutoff; test period was 49% busier):

| Metric | Value |
|---|---|
| Gain over Poisson (train rates) | **3.395 nats/event** |
| Gain over oracle Poisson (test rates) | **3.326 nats/event** |

Per-event NLL is not comparable across periods (densities in events/second shift with the rate); the difference from a Poisson baseline is the meaningful number. The Poisson baseline is deliberately weak — an hourly-rate Poisson is the fairer comparison and is on the roadmap.

**Diagnostics reject the single-kernel model.** Time-rescaled intervals z (should be i.i.d. Exp(1) if correct) on the test window: mean 0.832 (buy) / 0.796 (sell), max ≈35/47 vs ~12 expected. The uniform QQ plots plateau at ≈0.36 (buy) / 0.34 (sell) — and 1 − exp(−0.444) = 0.359, 1 − exp(−0.413) = 0.338 with the 21-day branching ratios. That match is structural: after an event, the model spends its whole excitation (integrated amount = branching ratio) within ~2 ms, so every real gap from a few ms to ~1 s maps to z just above the branching ratio. Real inter-arrival gaps are spread across many timescales; one exponential cannot represent that. Mean z < 1 additionally implicates the constant baseline (test period 49% busier).

Interpretation, honestly bounded: same-side ms clustering could be one aggressive order printed as several fills (exact-timestamp merging does not remove fills stamped ms apart), algorithmic child-order bursts, or latency effects — this analysis does not distinguish them. Near-zero cross-excitation at 2 ms says nothing about minute/hour-scale interaction; a single 2 ms exponential cannot see it. That is exactly what the v5 extension is for.

---

## Ongoing extension: multi-kernel, 3 months (preliminary — unconverged)

`bivariate_hawkes_process_v5.ipynb` generalises the model: Aug–Oct 2026, **1.96M events**, 60d/32d split, per-source decay rates, K=3 sum-of-exponentials kernel, hourly time-varying baseline.

What it currently shows, with the caveats attached:

- The 3-kernel fit's slowest component has an ~84 s timescale, and in that fit sell→buy cross-branching (~0.20) is much larger than buy→sell (~0.022), with spectral radius ~0.826 and sell→sell ~0.80. **If** this survives a converged refit, the correct headline becomes timescale-dependent: cross-excitation negligible at ms scale, material at minute scale.
- **It has not survived anything yet:** all 3 starts hit `MAX_ITER=200` with gradient norms 213–448, NLL spread ~20 across starts, and sell-side outgoing branching saturated at its parameterisation boundary (≈1.000). These numbers are a direction for investigation, not results.
- The model comparison is also confounded: the third specification changes kernels (1→3) *and* baseline (flat→hourly) simultaneously, with no 1-kernel/hourly or 3-kernel/flat ablations, and the Poisson baseline stays constant-rate even against the hourly model — inflating the apparent gain.

Next steps for v5 are in the Roadmap. I would rather label this clearly than let an unconverged fit sit in the repo looking authoritative.

---

## Method

Two event types, `b` (buy) and `s` (sell):

```text
λ_b(t) = μ_b + α_bb · E_b(t) + α_bs · E_s(t)
λ_s(t) = μ_s + α_sb · E_b(t) + α_ss · E_s(t)

E_k(t) = Σ_{t_i < t, type k}  exp(−β (t − t_i))        (one shared decay rate β)
```

- `α_ij` = instantaneous jump in type-i intensity from one type-j event; branching `B[i][j] = α_ij / β`.
- **Stability by parameterisation:** the optimiser works on unconstrained `z` mapped so each row sum of `B` lies in (0, 1) (`row_sum = sigmoid(z)`, split by sigmoid, `β = exp(z)`). Spectral radius ≤ largest row sum, so every candidate is stable — and near-criticality was reachable but not chosen.
- **O(N) excitation:** `E_n = Σ_{k<n} c_k exp(−β(t_n − t_k))` factorises as `exp(−β t_n) · Σ c_k exp(β t_k)`, evaluated in the log domain with `torch.logcumsumexp` — no N×N matrix. Data are processed in chunks with local times (keeping βt small), excitation state and compensator carried across chunk boundaries and gaps, float64 throughout. This is what makes ~0.5–2M-event MLE with autograd gradients practical on a GPU.
- Estimation: maximum likelihood, L-BFGS-B, multiple starts, analytic gradients via PyTorch autograd.

Formulas (likelihood, compensator, state carry, time-rescaling) are in the Appendix.

---

## Validation

I do not trust a likelihood I have not tried to break. Checks run (all passed for the canonical model; v5 carries an extended self-test):

- **Excitation vs brute-force sum:** match to ~1e-8 (caveat: checked at β=50, below the fitted 413, so mostly informative at early events — noted, to strengthen).
- **Segment/chunk identity:** `NLL(whole) == NLL(train) + NLL(test | carried state)` to −5.6e-11 on a 5,000-event slice — exercises the state-carry logic that the real OOS run barely touches (2 ms memory ⇒ carried state ≈ 0 at the cutoff).
- **Batch-size invariance:** chunk sizes 5k/10k/15k give NLL 105,303.243–105,303.247, β identical to 3–4 digits.
- **Multiple starts:** NLL agrees to ~0.01; no sign of multiple optima in this model class.
- **Stationary rates:** fitted model reproduces observed buy/sell rates to ~5 decimal places.
- **v5 self-test:** cross-excitation direction on a hand-computed case, engine NLL vs brute-force reference on simulated data, segment-chaining identity, autograd vs finite-difference gradients, time-rescaling at true parameters.
- **Out-of-sample design:** parameters fit on train only, state carried into test, oracle-Poisson comparison to separate clustering gain from rate gain.

**Bug postmortem (kept deliberately).** A first likelihood version passed the buy and sell streams as two components of a single recurrence, so the decay factor was never correctly applied. It produced a spurious one-directional 0.46 buy→sell excitation. I caught it by fitting simulated, perfectly symmetric data: buggy code returned `[[0.25, 0], [0.35, 0]]` against truth `[[0.30, 0.15], [0.15, 0.30]]`; corrected code recovers the symmetric truth. All numbers in this README are from the corrected code; the earlier numbers are discarded. Simulation-based validation is now my default for any point-process likelihood.

---

## Limitations

1. **No uncertainty quantification.** No standard errors, CIs, or bootstrap — and cross-terms move 2–4× across windows. Every branching number above needs an interval next to it.
2. **Merge-window sensitivity not tested (the make-or-break check).** Only exactly-equal timestamps are merged. If same-side excitation collapses when merging within 100 µs / 1 ms / 5 ms, the ms clustering is largely parent-order splitting, not herding. Until this is run, the mechanism behind same-side dominance is unresolved.
3. **Single instrument, spot only, prints not orders.** BTCEUR is thinner than dollar pairs and may be shaped by cross-venue arbitrage; one parent order generates many prints.
4. **This does not test the unified theory.** Price and quantity are discarded (no marks); there is no volatility analysis, no sign-autocorrelation decay, no Hurst exponent, no κ estimation under the theory's assumptions, and no citation trail to the specific paper yet. It tests a Hawkes model *motivated by* the theory. The theory's setting is near-critical with long (power-law) memory; spectral radius 0.49 at ms scale says nothing about criticality at longer scales — and the QQ diagnostics show misspecification in exactly that dimension.
5. **Identifiability in v5:** slow kernel (~84 s) vs hourly baseline vs regime shifts are partially confounded; per-source β (v5) vs shared β (canonical) is a modelling change that needs explicit justification and ablation.
6. **Diagnostics incomplete:** no residual autocorrelation, no KS p-values (distance only in v5), no mean-z-by-hour, no trade-ID contiguity / gap / outage checks (relevant to the z ≈ 35–47 outliers — data gaps vs quiet hours not yet distinguished). Simultaneous buy+sell timestamps (75 in October; 282 in v5) are treated as non-interacting — defensible, now disclosed.
7. **Not a trading result.** No price information, nothing here shows a profitable strategy.

---

## Roadmap

1. **Converged v5 refit + ablations:** raise iteration cap, warm-start 3-kernel from 1-kernel, assert gradient norm and check boundary saturation before quoting any branching ratio; add the missing 1-kernel/hourly and 3-kernel/flat specs; hourly-Poisson baseline for fair comparison.
2. **Uncertainty:** day-block bootstrap (or Hessian-based SEs), reported next to every branching estimate, especially cross-terms.
3. **Merge-window robustness:** refit merging same-side prints within 100 µs / 1 ms / 5 ms; day-level fits; trade-ID contiguity and price-level checks on clustered prints.
4. **Diagnostics completion:** mean z by hour/day, locate largest-z intervals in time (data gaps?), plateau-band interval share, lag-1 autocorrelation of z, KS test for Exp(1).
5. **Link back to the theory:** sign-autocorrelation decay and Hurst exponent of aggregate signed flow on the same data; compare with long-memory kernel implications; add proper citations.
6. **Packaging:** extract the engine into a `.py` module with the self-test as pytest, pinned `requirements.txt`, data-download script with checksums, QQ figures embedded in this README, rename/archive exploratory notebooks.

---

## Repo guide

| File | Status |
|---|---|
| `bivariate_hawkes_proces.ipynb` | **Canonical.** October 2026 single-kernel study behind every validated number above. (Filename typo is mine; renaming is on the roadmap — content is the deliverable.) |
| `bivariate_hawkes_process_v5.ipynb` | **Work in progress.** 3-month multi-kernel extension; self-tests are solid, headline fit is unconverged — see status section above before quoting anything from it. |
| `first_unified_theory_implementaition.ipynb` | **Exploration / lab notebook.** Interarrival and gap analysis, univariate fits, and the earlier buggy likelihood discussed in the postmortem. Kept for provenance; contains stale outputs (e.g. β pinned at a bound) and is not a deliverable. |

Notebooks currently carry minimal narrative markdown (mostly code + outputs); this README is the narrative. Extracting the engine into a module is roadmap item 6.

---

## Reproducibility

Honest status: **not yet one-command reproducible.** Data are not in the repo and there is no download script or pinned requirements file yet; notebooks assume Colab-style paths (`/content/...`) and a CUDA GPU.

What you need to rerun the canonical study:

1. Binance spot trade archive file `BTCEUR-trades-2026-10.csv` (columns: trade_id, price, qty, quote_qty, timestamp µs, is_buyer_maker, is_best_match), placed at the path in the first data cell (edit as needed).
2. Python with PyTorch (CUDA used here), NumPy, pandas, SciPy, matplotlib, seaborn.
3. Run `bivariate_hawkes_proces.ipynb` cells in order: imports → data/signing → event construction → GPU tensors → excitation/likelihood → batched fit → validation checks → out-of-sample → time-rescaling → QQ plots.
4. Do **not** pass the full-month fit to the out-of-sample function; that leaks the test period. Restart the runtime after redefining the likelihood to clear stale definitions.

Roadmap item 6 (module + pytest + pinned requirements + data script with checksums) is what turns this into a fresh-clone-runnable repo.

---

## Skills demonstrated

Point-process modelling (bivariate Hawkes MLE at 0.5–2M event scale) · O(N) likelihood engineering (`logcumsumexp` excitation, chunked state carry, float64 numerics) · GPU/autograd optimisation with stability-by-parameterisation · simulation-based validation and bug postmortems · out-of-sample evaluation design (oracle baselines, leakage awareness) · time-rescaling diagnostics and structural interpretation of QQ plots · honest reporting of negative/diagnostic results · market microstructure data handling (aggressor signing, print merging and its confounds)

---

## Appendix: formulas and data details

**Data details (canonical study).** Period 2026-10-01 00:00:01 to 2026-10-31 23:59:58 UTC (T = 2,678,397 s ≈ 31.0 days), microsecond timestamps, 685,061 raw trades, no missing values after cleaning. Event construction merges prints on (timestamp, side), price ignored: 255,423 buy events, 280,726 sell events, 536,149 total (78.3% of prints; 149k prints shared an exact timestamp and side), 536,074 unique event timestamps, 75 timestamps with both sides. Mean rates 0.0954 buys/s, 0.1048 sells/s. Merging removes same-microsecond prints of one order; same-order prints stamped µs–ms apart are not merged (see Limitations 2).

**Log-likelihood** over `[0, T]` with events `t_n` of type `k_n`:

```text
log L = Σ_n log λ_{k_n}(t_n)  −  ∫_0^T (λ_b + λ_s) dt

∫_0^T (λ_b + λ_s) dt = (μ_b + μ_s) T
                        + (α_bb + α_sb)/β · Σ_{buy events}  (1 − e^{−β(T − t_i)})
                        + (α_bs + α_ss)/β · Σ_{sell events} (1 − e^{−β(T − t_i)})
```

**Excitation in O(N):**

```text
log E_n = −β t_n + logcumsumexp_k( β t_k + log c_k )      (over earlier events of that type only)
```

with chunk-local times and excitation state carried between chunks, including the compensator across gaps.

**Carrying state between windows.** The state just after the last event is decayed by `exp(−β · gap)` to the next window's first event, and the compensator over the gap is
`(μ_b + μ_s) · gap + [(α_bb + α_sb) · E_b + (α_bs + α_ss) · E_s] · (1 − e^{−β · gap})/β`.

**Time-rescaled intervals.** Between consecutive buy events at `t_{i−1}` and `t_i`: `z_i = ∫ λ_b ds`, evaluated in closed form from the post-event excitation states and the decay factor `(1 − e^{−β Δt})/β`. If the model is correct, `z_i` are i.i.d. Exp(1) and `u_i = 1 − exp(−z_i)` is Uniform(0, 1). The plateau argument: for gaps ≫ 1/β, `z ≈ branching ratio + μ·gap`, so `u` piles up near `1 − exp(−branching ratio)`.

**Out-of-sample numbers (21d train / 10d test).** Train NLL 170,520.4 (0.543/event); test NLL −61,399.4 (−0.276/event; negative because densities are per-second and the test period is busier); Poisson NLL 692,728.2 (train rates), 677,309.0 (oracle test rates). Consistency: train + test NLL under 21-day parameters = 109,121 vs 105,303 in-sample full-month. Time-rescaling intervals: 103,716 buy, 118,402 sell; mean z 0.832/0.796, max z ≈35/47 (baseline-only gaps of ≈756 s / 895 s). Exponential QQ: below diagonal to theoretical ≈3, above diagonal ≈4–8, empirical ≈20–35 (buy) / 20–47 (sell) at theoretical ≈9–12. Uniform QQ: below diagonal by up to ~0.15–0.2 mid-range, plateau ≈0.36/0.34 over theoretical ~0.35–0.5.
