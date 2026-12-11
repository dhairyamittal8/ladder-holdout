# Why the guarantees hold

This file proves every validity claim the code makes, one statement at a time, so that a reader can check them without trusting the tests. Notation: events t = 1, 2, ... arrive in order; F_t is everything known after event t (outcomes, odds, forecasts); before event t the model publishes p_t and the market quotes odds o_t, both F_{t-1}-measurable ("predictable"); y_t is the outcome. Probabilities are vectors over the K outcomes.

A **test martingale** for a null H is a process M_t ≥ 0 with M_0 = 1 and E[M_t | F_{t-1}] ≤ M_{t-1} under every distribution in H (strictly, a test supermartingale; every statement below needs only the inequality). An **e-value** is a random variable X ≥ 0 with E[X] ≤ 1 under H.

Two standard facts carry almost everything.

**Fact A (Ville, 1939).** If M is a test martingale, P(sup_t M_t ≥ 1/α) ≤ α. So rejecting the first time M_t ≥ 1/α is a level-α test that may be checked after every event and stopped at any time, and 1 / max_{s≤t} M_s is a p-value valid at every stopping time.

**Fact B (optional stopping).** If M is a test martingale in a filtration G and τ is a G-stopping time (possibly infinite), then M_τ (with M_∞ := lim inf M_t) is an e-value. Proof: Fatou's lemma on M_{τ ∧ t}.

---

## 1. The market e-process (`MarketEProcess`, point null)

**Claim.** Under H_q: "given F_{t-1}, y_t has distribution q_t for every t", the process
E_t = Σ_λ w_λ Π_{s≤t} r_s^λ(y_s) / q_s(y_s), with r_s^λ = λ p_s + (1 − λ) q̃_s, is a test martingale, for any predictable q̃_s (the bettor's market part) and any fixed prior w on the λ grid.

**Proof.** For one λ, the factor r_t^λ(y_t)/q_t(y_t) is nonnegative and E[r_t^λ(y_t)/q_t(y_t) | F_{t-1}] = Σ_k q_t(k) r_t^λ(k)/q_t(k) = Σ_k r_t^λ(k) = 1, because p_t and q̃_t are predictable probability vectors (if q_t(k) = 0 the outcome k has probability 0 and does not enter). A product of such factors is a martingale with mean 1, and a convex combination of martingales with mean 1 is one too. ∎

Nothing is assumed about how p_t is produced: the model may be retrained, swapped or switched off between events. Skipping an event is the same as setting λ-independent factor 1 for it, which keeps the property. What would break it is a forecast that depends on y_t, which is what the ledger (section 7) rules out.

The `reference="plugin"` option sets q̃_t to the null member that fitted best up to t − 1. That member is F_{t-1}-measurable, so the claim covers it.

## 2. Margin-robust composite null (universal inference)

With decimal odds the fair probabilities are not observed. A null family {q_θ : θ ∈ Θ} (power de-vig, Shin, or their union) lists the candidate ways to remove the margin. H_Θ: "for some θ ∈ Θ, y_t ~ q_{θ,t} given F_{t-1} for all t".

**Claim.** U_t = N_t / sup_θ L_t(θ), with N_t = Σ_λ w_λ Π_{s≤t} r_s^λ(y_s) and L_t(θ) = Π_{s≤t} q_{θ,s}(y_s), satisfies U_t ≤ M_t^{θ*}, where θ* is the true member and M^{θ*} is the test martingale of section 1 with q = q_{θ*}. Hence Fact A applies to U, and U at any stopping time is an e-value.

**Proof.** The denominator is at least L_t(θ*), so U_t ≤ N_t / L_t(θ*) = M_t^{θ*}. The numerator does not depend on θ, which is what makes the bound go through (Wasserman, Ramdas and Balakrishnan, 2020). Flooring a member's probability at 1e-300, as the code does to avoid log 0, only increases the denominator, so it keeps the bound. ∎

## 3. A bookmaker whose margin removal drifts (`max_changes = C`)

H_C: "there is a sequence θ*_1, θ*_2, ... in Θ that changes value at most C times (and, if period labels are given, only at an event whose period differs from the previous event's), such that y_t ~ q_{θ*_t, t}". The labels must be fixed in advance (a calendar), so the set of allowed paths does not depend on outcomes.

**Claim.** U_t = N_t / max_{π ∈ P_C} Π_{s≤t} q_{π_s, s}(y_s), where P_C is the set of allowed member paths, is at most the test martingale for the true path, so the conclusions of section 2 hold.

**Proof.** Same argument: the true path is in P_C, so the maximum is at least its likelihood. The recursion in `_step_den` computes the maximum exactly: V_t[c, g] is the best log-likelihood among allowed paths with c changes that sit at member g at time t; staying gives V_{t-1}[c, g], switching gives max_h V_{t-1}[c − 1, h] (it also allows "switching" to the same member, which is a path with fewer real changes and therefore already allowed). Where switching is not allowed, only the first term is used. ∎

The cost is O(C · |Θ|) per event. The price of the robustness is that the denominator grows with the number of paths: it is at most the likelihood of the true path times the number of paths, which bounds how much evidence is lost: there are at most |Θ| (|Θ| n)^C allowed paths after n events, so at most log |Θ| + C log(|Θ| n) nats.

## 3b. A bookmaker who re-shades every match (`HullEProcess`, `referee(per_match=True)`)

Section 3 pays for every allowed switch. A bookmaker who picks its favourite-longshot tilt afresh for every fixture needs C = n, and then the bound of section 3 is useless. The hull null removes the path from the problem.

H_hull: "for every t there is a distribution π_t in the convex hull of {q_{g,t} : g ∈ Θ}, which may depend on F_{t-1} in any way, with y_t ~ π_t given F_{t-1}". It contains H_Θ and every H_C, and also every per-match mixture of members, so it is the largest null that the family can describe.

**Claim 1 (validity).** Let E_t be a non-negative vector over the K outcomes, fixed before y_t, with q_{g,t} · E_t ≤ 1 for every member g. Then Π_{s≤t} E_s(y_s) is a non-negative supermartingale under every distribution in H_hull, and so is any fixed-weight mixture of such products. Fact A (Ville) applies.

**Proof.** For π_t = Σ_g w_g q_{g,t} with w in the simplex, E[E_t(y_t) | F_{t-1}] = π_t · E_t = Σ_g w_g (q_{g,t} · E_t) ≤ 1. The product of factors with conditional mean at most 1 is a supermartingale, and a mixture with weights fixed in advance (here over λ) is one too. ∎

The code makes the constraint hold exactly: after the solver it divides E_t by max(1, max_g q_{g,t} · E_t). So validity does not depend on how well the optimisation below converged, only power does.

**Claim 2 (which E_t).** For a belief r_t, the E_t that maximises the expected log growth Σ_k r_{t,k} log E_k under those constraints is E_k = r_k / π*_k, where π* is the reverse information projection of r onto the hull, π* = argmin_{π ∈ hull} KL(r ‖ π). The growth is KL(r ‖ π*). If r is in the hull, E = 1 and nothing is bet.

**Proof.** This is the numeraire e-variable of Larsson, Ramdas and Ruf for a finite outcome space. The problem is concave with linear constraints, so the KKT conditions hold at the optimum: r_k / E_k = Σ_g μ_g q_{g,k} with μ ≥ 0 and μ_g = 0 for slack constraints. Multiplying by E_k and summing over k gives 1 = Σ_g μ_g (q_g · E) = Σ_g μ_g, so π* := Σ_g μ_g q_g is in the hull and E_k = r_k / π*_k. For any π in the hull, KL(r ‖ π) − KL(r ‖ π*) = Σ_k r_k log(π*_k / π_k) = −Σ_k r_k log(π_k E_k / r_k) ≥ −log Σ_k π_k E_k = −log(π · E) ≥ 0 by Jensen and the constraint. So π* is the KL projection, and the optimal growth is Σ_k r_k log E_k = KL(r ‖ π*) (Grünwald, de Heide and Koolen, 2024, call π* the RIPr). ∎

**Claim 3 (fractions).** If E is the numeraire for r and π* = r / E its projection, then for every λ in [0, 1] the fraction 1 + λ (E − 1) is the numeraire for the belief λ r + (1 − λ) π*.

**Proof.** It is feasible: q_g · (λ E + (1 − λ) 1) = λ q_g · E + (1 − λ) ≤ 1. The multipliers μ of Claim 2 satisfy the KKT conditions for the new belief: (λ r_k + (1 − λ) π*_k) / (λ E_k + 1 − λ) = π*_k (λ E_k + 1 − λ) / (λ E_k + 1 − λ) = π*_k = Σ_g μ_g q_{g,k}, and every constraint with μ_g > 0 is still tight, because q_g · E = 1 and q_g · 1 = 1 there. ∎

So the code solves one problem per event, for the model's own p_t, and mixes the products of 1 + λ (E_t − 1) over λ in {0, 0.1, ..., 1} (a universal portfolio over the betting fraction). The belief it shrinks towards is the model's own projection on the hull, not the proportional price; on 12 simulated leagues this gave the same evidence as shrinking towards the proportional price (mean final log e 7.50 against 7.51) at a tenth of the cost.

The solver is a log-barrier Newton method on the primal problem, vectorised over events (barrier weights 1e-2 down to 1e-9, six Newton steps each). On simulated 3-outcome football markets its growth is within 2e-5 nats per event of a 40-step solve (7e-7 on average); `tests/test_numeraire.py` checks it against brute force for K = 2.

**What it costs.** The model is credited only for the part of its disagreement with the market that no re-shading of the odds explains, KL(r ‖ hull) instead of KL(r ‖ q_{θ*}). The cost does not grow with the number of events or switches, unlike section 3. A model whose only "edge" is knowing the bookmaker's tilt better than the family's single best member gets nothing, by design.

**On the board and in the edge map.** `Leaderboard(per_match=True)` and `edge_map(per_match=True)` give each model or segment this e-process in place of section 2's. Sections 6 and 8 need only that each is an e-process under its null, which Claim 1 gives.

**Batches and books.** With batches, the factor for batch b is 1 + u c_b D_b with D_b = mean over the batch of (E_t(y_t) − 1) and c_b = 1 / max(−mean_t min_k (E_{t,k} − 1), 1e-12), mixed over u as in section 5c. Each event's distribution given the earlier batches lies in the hull, so E[D_b | F] ≤ 0 by linearity whatever the dependence inside the batch, and E_t(y_t) ≥ min_k E_{t,k} keeps the factor non-negative. With several bookmakers the evidence is the minimum over books, as in section 5d.

## 4. Profit at the real odds (`KellyWealthEProcess`)

H_profit: "for every t and every outcome k, o_t(k) · P(y_t = k | F_{t-1}) ≤ 1" (no bet has positive expected value at the quoted odds, margin included).

**Claim.** The wealth of a bettor who stakes a predictable fraction vector f_t ≥ 0 with Σ_k f_t(k) ≤ 1 and is paid at o_t is a test supermartingale, and so is any average of such bettors.

**Proof.** Wealth multiplies by 1 − Σ_k f_t(k) + f_t(y_t) o_t(y_t). Its conditional mean is 1 − Σ_k f_t(k) + Σ_k f_t(k) o_t(k) P(y_t = k | F_{t-1}) ≤ 1 − Σ_k f_t(k) + Σ_k f_t(k) = 1. ∎

The code's bettors use exact multi-outcome Kelly fractions for beliefs λ p_t + (1 − λ) q̃_t, scaled by a fixed factor, so f_t is predictable and the claim applies.

## 5. Accuracy: is the model's log loss lower than every de-vig member's?

For each member θ the per-event log-loss gain is d_t(θ) = log p_t(y_t) − log q_{θ,t}(y_t), clipped to a known bounded range for the exact interval. A confidence sequence (CS) for its running mean is valid at all times simultaneously (betting CS of Waudby-Smith and Ramdas, 2024; asymptotic CS of Waudby-Smith et al., 2024).

**Claim (intersection-union).** Reporting "the model beats every member" when every member's CS lies above 0 is wrong with probability at most α, with no correction for the number of members.

**Proof.** The claim is false only if some member θ0 has mean gain ≤ 0. It is then reported only if θ0's CS excludes its own true mean, which has probability at most α. ∎

**What "mean" means here.** The coverage guarantee is for a gain whose conditional mean is the same at every event. If the model's advantage changes over time (it learns, or the market adapts), there is no single mean to cover, and the running intersection of the intervals can even come up empty. The code then sets a flag (`empty` on `BettingCS`, `gain_cs_no_constant_mean` in the referee, ledger and certificate) and keeps the last non-empty interval, which contains the empty set and so claims nothing new. Read that flag as "no constant gain fits these data". For questions about a changing edge, use the information e-process (sections 1 to 3), which is valid for any pattern of conditional means, or the change detector in section 9.

## 5b. Is the model honest about its own confidence? (`CalibrationEProcess`)

Null: y_t ~ p_t given the past, the model's own forecast. For β > 0 let p_{β,t} ∝ p_t^β (β < 1 flattens, β > 1 sharpens).

**Claim.** E_t = (1/|B|) Σ_{β∈B} Π_{s≤t} p_{β,s}(y_s) / p_s(y_s) is a test martingale under the null, so P(sup_t E_t ≥ 1/α) ≤ α.

**Proof.** p_{β,s} is a function of p_s alone, fixed before y_s. Under the null E[p_{β,s}(y_s) / p_s(y_s) | past] = Σ_k p_s(k) p_{β,s}(k) / p_s(k) = 1 (sum over outcomes with p_s(k) > 0, which carry all the null's mass). So each product is a nonnegative martingale with mean 1, and so is their average. Ville's inequality finishes. ∎

**Offsets per outcome.** With `shifts`, each alternative is p_{β,δ,t} ∝ p_t^β exp(δ) for an offset vector δ with δ_0 = 0, over a grid of β and δ, mixed with prior weights π summing to 1: half on the δ = 0 members (uniform over β) and half uniform over the rest. The proof above goes through unchanged, because p_{β,δ,t} is still a function of p_t alone and a π-weighted average of test martingales is one. Since the δ = 0 members carry half the weight, E_t with offsets is at least half of E_t without them, at every t, on every record: the wider test can lose at most log 2 of evidence against a pure tempering alternative (checked in the tests).

The referee names an outcome only when calibration is rejected, the data favour the offset members over the δ = 0 members by a Bayes factor of at least 3 (prior odds 1), and the posterior's average forecast for that outcome moves by at least one percentage point when the offsets are added. That naming is descriptive, not a second test. In simulation it never named an outcome when the truth was pure tempering (p^0.8 or p^1.25, 60 records each).

The posterior mean of β under the uniform prior is reported as the tempering the record supports. The test can reject for a model with real information that is overconfident, and pass a model with no information that is calibrated (the market itself): it is a separate question from sections 1 to 5.

## 5c. Results that move together inside a batch (`BatchMarketEProcess`, batch modes)

Sections 1 to 5b multiply one factor per event, so they need each outcome to follow the null given everything
before it, including the other results of the same matchday. Matches played at the same time can move together
(weather, a refereeing directive, any common shock) while each still has the market's price as its own
probability. Batch mode needs only that: within a batch B of m events the joint law may be anything, as long as
each event's marginal, given the past batches, is the null's.

**Claim.** Fix a null member q. For event i in B let δ_i = p_i(y_i) / q_i(y_i) − 1 and δ_i^min = min_k p_i(k) / q_i(k) − 1,
and let D = (1/m) Σ_i δ_i, D^min = (1/m) Σ_i δ_i^min and c_max = 1 / (−D^min) (capped above). For a share u in (0, 1)
the batch factor F_u = 1 + u c_max D is non-negative and E[F_u | past batches] = 1 under any joint law of the
batch's outcomes with marginals q_i. So Π_B F_u is a test martingale over batches, the uniform mixture over u is one
too, and the minimum over the null family's members is at most the true member's, which gives Ville's bound as in
section 2.

**Proof.** E[δ_i | past] = Σ_k q_i(k) p_i(k) / q_i(k) − 1 = 0 for each i, using only i's marginal; expectation is
linear, so E[D | past] = 0 whatever the dependence between the δ_i. Each δ_i ≥ δ_i^min, so D ≥ D^min ≥ −1/c_max and
F_u ≥ 1 − u > 0. c_max, p and q are fixed before the batch is played. ∎

The same argument covers the profit test (δ_i is the net return of a full-Kelly bet at the quoted odds, whose mean is
at most 0 under "no outcome has positive value", so the product is a supermartingale) and the calibration test
(q is the model's own forecast and p one of the tempered or offset alternatives, mixed with the prior of 5b).
For small edges the best u c_max is about m times the single-event Kelly weight, so little power is lost; with one
event per batch and the point null the factor is the λ-mixture of section 1 with λ = u c_max.

The accuracy intervals in batch mode treat each batch's mean gain as one observation. The exact betting CS needs
only that these are bounded and that their conditional mean given the past batches is constant, so dependence
inside a batch is allowed; the interval then covers the average over batches of the batch-mean gain.

The edge map in batch mode runs `BatchMarketEProcess` inside each segment on that segment's part of each batch,
which is still a batch of events with the null's marginals. The late-edge detector settles by batch too (section 9).

## 5d. Several bookmakers (`referee(odds={book: odds, ...})`)

Null: at least one of the bookmakers b = 1..B is calibrated, in the sense of section 2 (one member of its de-vig
family gives the outcome probabilities given the past). Let E^b_t be book b's e-process of section 2 (or 5c in batch
mode) and E_t = min_b E^b_t.

**Claim.** P(sup_t E_t ≥ 1/α) ≤ α under that null.

**Proof.** If book b* is calibrated, E^{b*}_t is at most a test martingale (section 2), and E_t ≤ E^{b*}_t at every
t, so {sup_t E_t ≥ 1/α} ⊆ {sup_t E^{b*}_t ≥ 1/α}, which has probability at most α by Ville's inequality. ∎

The accuracy lower bound against every member of every book is the intersection-union argument of section 5 over
the larger set of members. The profit test bets at o_k = max_b o^b_k; its null, "no outcome has positive expected
value at the best price on offer", keeps every bettor's wealth a supermartingale as in section 4. When Σ_k 1/o_k < 1
on an event that null is impossible (the prices together guarantee a profit), and the referee counts such events.
In the edge map each segment's e-value is the minimum over books, an e-value for "at least one book is calibrated on
this segment" by the same argument at the fixed final time.

## 5e. Does the price move towards the model? (`ClosingLineEProcess`)

Null: the market's fair price is a martingale from the time of the forecast to the close, E[q_close,i | F_open,i] =
q_open,i, where F_open,i holds everything up to event i's opening price and the model's forecast (and, with batches,
everything before the batch). Let s_i = (p_i − q_open,i) / max_k |p_ik − q_open,ik| (0 if the model agrees with the
price), x_i = s_i · (q_close,i − q_open,i) and m_i = min_k s_ik − s_i · q_open,i.

**Claim.** For a batch B with mean move X = mean_{i∈B} x_i and M = mean_{i∈B} m_i, c_max = 1/(−M) and u in (0, 1), the
factor 1 + u c_max X is non-negative and has conditional mean 1 under the null, whatever the joint law of the closing
prices in the batch. So the mixture over u of the products is a test martingale and Ville's inequality applies.

**Proof.** x_i is linear in q_close,i, so E[x_i | F] = s_i · (E[q_close,i | F] − q_open,i) = 0, and so E[X | F] = 0.
Any closing price lies in the simplex, whose corners are the unit vectors e_k, and a linear function is smallest at a
corner: x_i ≥ min_k s_i · (e_k − q_open,i) = m_i. So X ≥ M = −1/c_max and the factor is at least 1 − u > 0. s_i, m_i and
c_max are fixed at the open. ∎

The null fixes only the mean of the closing price, so a payoff linear in it is the only kind whose expectation is
known, and c_max is the largest stake that can never go negative: the test bets as hard as the null allows. The null
can fail without any skill if the market drifts predictably (favourites shortening through the week), so the
summary reports the size of the move as well as the evidence.

## 5f. At which prices does following the model pay? (`dominance.murphy`)

For outcome k and a price θ in (0, 1), the elementary score difference is
d_i(k, θ) = (1{p_ik > θ} − 1{q_ik > θ}) · (z_ik − θ), with z_ik = 1{y_i = k}: the profit of backing k at price θ (stake
θ, a win pays 1) whenever the model's probability is above θ, minus the same for the market. Every proper scoring rule
for the event "k happens" is a mixture over θ of these (Schervish 1989; Ehm, Gneiting, Jordan and Krüger 2016), so a
model whose differences are positive at every θ is better under every proper score. For a band [a, b) of prices, the
test statistic is the average over θ uniform on [a, b), D_i = (1/(b − a)) ∫ d_i(k, θ) dθ, computed exactly: d is
non-zero only for θ between q_ik and p_ik, where it equals sign(p_ik − q_ik) (z_ik − θ). The "all" statistic averages
over every outcome and over θ in the whole range.

Null for one cell (outcome, band): E[D_i | F_{i−1}] ≤ 0 for every i: given the past, following the model is never
better in expectation. If some market member q is the true probability, every cell's null holds for that member:
E[d_i | F] = (1{p > θ} − 1{q > θ})(q − θ) ≤ 0, because the first factor is ≤ 0 when q > θ and ≥ 0 when q ≤ θ.

**Claim.** Let w_i = min(D_i over the possible outcomes y_i) (fixed before the outcome, and negative whenever the two
forecasts straddle any price in the band). For u in (0, 1), the product of 1 + u D_i / (−w_i) over events with w_i < 0
is a test supermartingale under the null, and so is the average over a fixed grid of u.

**Proof.** The factor is at least 1 − u > 0 because D_i ≥ w_i, and its conditional mean is 1 + u E[D_i | F] / (−w_i) ≤ 1
since w_i is known at time i − 1. ∎

With batches the factor is 1 + u D̄_B / (−W̄_B) with batch means, valid under any dependence inside a batch for the
same reason as section 5c. With odds, each cell's e-value is the minimum over the null family's members (and over
bookmakers): to claim "better than the market" the model must beat each member, an intersection-union test. Both
directions are tested; under "better" the null of "worse" can hold too (better on some matches, worse on others), so
each cell's e-value is multiplied by 1{its average gain points that way against every member}, which can only lower
it, and the 2H e-values (H = outcomes × bands + 1) go to weighted e-BH, half the weight on the two "all" rows. The
e-values are read at the end of the record, a fixed time.

What a certification means: the per-match null is rejected, so on at least some matches the model's bettor was
better in expectation, and on average it was. It is not a confidence interval for the average gain; the accuracy
section gives that for the log score. The bet sizes 1/(−w_i) put more weight on matches where the two forecasts are
close to each other, where one match tells the two apart most cheaply. On a no-margin league where the model is the
truth and the market is noisy, after 2,280 matches the "all" row's median e-value was 344 with these bet sizes and 61
with one bet size for every match (both mixed over the same kind of grid). Henzi and Ziegel (2022) build e-values for comparing binary probability
forecasts under one proper score; Choe and Ramdas (2024) give anytime confidence sequences for average score
differences. The band pooling, the predictable worst-case scaling, the de-vig family and the two-direction e-BH are
this package's.

## 6. Many models at once: false discovery rate

A board receives models j = 1, 2, ... over time, each with its own null H_j and evidence. R is the number of certified models and V the number of certified true nulls; FDR = E[V / max(R, 1)].

### 6a. e-BH (batch)

**Claim (Wang and Ramdas, 2022).** With e-values e_1..e_m and weights w_j ≥ 0 summing to m, certifying the k largest values of w_j e_j, where k is the largest count with the k-th largest ≥ m / (α k), gives FDR ≤ α Σ_{j null} w_j / m ≤ α, under any dependence.

**Proof.** If j is certified then w_j e_j ≥ m / (α R), so 1{j certified} / R ≤ α w_j e_j / m. Summing over nulls and taking expectations, FDR ≤ α Σ_{null} w_j E[e_j] / m. ∎

`edgemap.py` uses this with half of the weight on the "all events" segment.

### 6b. Asynchronous e-LOND (the live board, `OnlineEFDR`)

Model j gets a share γ_j ≥ 0 of the budget with Σ_j γ_j ≤ 1, fixed when it is submitted (it may depend only on its submission number). At any moment its bar is b_j(D) = 1 / (α γ_j (D + 1)), where D is the number of *other* models certified so far. A model is certified the first time its evidence reaches its current bar, and certifications are never withdrawn.

**Claim.** If for every null j there is a random variable X_j ≥ 0 with E[X_j] ≤ 1 such that "j certified" implies X_j ≥ b_j(D_j), where D_j is the number of other certifications at the time j is certified, then FDR ≤ α Σ_{null} γ_j ≤ α, under any dependence between models.

**Proof.** At the time j is certified, D_j ≤ R − 1, because certifications are permanent. So 1{j certified} / R ≤ 1{j certified} / (D_j + 1) = α γ_j b_j(D_j) 1{j certified} ≤ α γ_j X_j. Summing over the nulls and taking expectations gives the claim. ∎

The bars only fall as other models are certified, and the loop in `update()` re-checks until nothing changes, so the order in which models are examined within one round does not matter for the claim.

`default_gamma` follows the LORD++ shape γ_j ∝ log(max(j, 2)) / (j e^{√log j}). That series converges very slowly: terms up to j = 10^8 add to about 8.10 and the tail beyond to about 4.54 (bounded by an integral), so the constant 0.0790 keeps the total below 1. `uniform_gamma(m)` gives 1/m to each of the first m models.

**Which X_j?** This is where the two scopes differ.

- *Board scope.* H_j: "the market is calibrated given everything on the board" (the filtration G of the whole board). Model j's e-process is a G-test martingale, and its certification time τ_j is a G-stopping time, because the board decides from G. Take X_j = e_j(τ_j) (or its final value if j is never certified). By Fact B, E[X_j] ≤ 1, and certification means X_j ≥ b_j(D_j) by construction.
- *Model scope.* H_j: "model j adds nothing to its own market", so e_j is a test martingale only in model j's own filtration. The board's stopping time depends on other models and need not be a stopping time there, so Fact B is not available. Instead the board compares an adjusted running maximum F_j(max_{s≤t} e_j(s)) with the bar, using the step adjuster F_j(y) = Σ_{d<K} b_j(d) 1{y ≥ K b_j(d)}. Take X_j = F_j(sup_t e_j(t)). Then: (i) F_j is nondecreasing and the running maximum only grows, so certification at time τ means X_j ≥ F_j(max_{s≤τ} e_j(s)) ≥ b_j(D_j); (ii) E[X_j] = Σ_{d<K} b_j(d) P(sup e_j ≥ K b_j(d)) ≤ Σ_{d<K} b_j(d) / (K b_j(d)) = 1 by Fact A. ∎

With K levels, a model is certified at its d-th bar only after its evidence reaches K times that bar; this is the price of the stronger, per-model statement, and it is why model scope is about as powerful as online Bonferroni in the experiments. `adjust_max` is the smooth adjuster κ y^{1−κ} of Dawid et al. (2011), also an e-value for the running maximum.

**Several bookmakers and matchdays on the board.** With odds from several bookmakers, model j's evidence is e_j(t) = min_b e_{j,b}(t), the minimum of its per-book e-processes, and its running maximum is max_{s≤t} min_b e_{j,b}(s). Under H_j some book b* is calibrated, so e_j(t) ≤ e_{j,b*}(t) at every t, a test martingale in the scope's filtration (5d). In board scope, X_j = e_j(τ_j) ≤ e_{j,b*}(τ_j), whose mean is at most 1 by Fact B. In model scope, max_{s≤t} e_j(s) ≤ max_{s≤t} e_{j,b*}(s) and F_j is nondecreasing, so X_j = F_j(sup e_j) ≤ F_j(sup e_{j,b*}) and the bound E[X_j] ≤ 1 above applies to the right side. With `batch=`, each e_{j,b} is the batch e-process of 5c, a test martingale over batches whatever the dependence inside a batch, and the board updates only when a batch is complete, so the certification times are stopping times of the batch filtration; both arguments go through with "event" read as "batch". A model's forecasts for a batch must be fixed before any result of that batch is known, as in 5c.

## 7. The ledger (`PrecommitLedger`)

Everything above needs p_t to be fixed before y_t. The ledger publishes c_t = SHA-256(event id, p_t, nonce_t) before the event and reveals (p_t, nonce_t) after it.

**Claim.** If SHA-256 is collision resistant, a producer cannot reveal a forecast different from the one committed, except with negligible probability; and because the nonce is 128 random bits, the commitment reveals nothing useful about p_t before the event.

The certificate check also recomputes the e-value in canonical order (kick-off time, then id), rejects events with no commitment or a commitment after kick-off, and rejects finished events left unsettled. These close the remaining ways to inflate the running maximum: reordering events and dropping losing events after the fact. A producer who skips an event *before* it starts is allowed; section 1 shows that skipping by a predictable rule keeps validity.

**The verifier's clock.** "Finished but never settled" needs a reference time. The certificate's `issued_at` is written by the producer and is not hashed, so it could be backdated to keep a losing event inside its grace period. The check therefore uses the latest of `issued_at`, the latest start time of any settled event (the producer was demonstrably active then), and the verifier's own clock when given (`as_of`; the command line uses the current time by default). Backdating then hides nothing that the verifier's clock can see.

**The market price.** The information test is only as honest as the odds it is scored against. Odds written at settlement are written after the result, so a producer could pick a worse closing line from some other bookmaker to flatter the model. `commit(..., odds=...)` or `market_probs=...` puts the price into the hashed commit entry before the event; settlement must then use exactly that price, and the verifier rejects a settlement that states a different one. `recomputed["committed_prices"]` counts the events whose price was locked in this way, and `require_committed_prices=True` (`--require-committed-prices`) demands it for every event. Prices given only at settlement are a claim to check against an outside archive of closing odds.

**Published heads.** A careful forger can edit an entry and rebuild every hash, anchors included, so the file is internally consistent. What it cannot do is change what was published at the anchors' places before the edit. `verify_certificate(..., published_heads=[...])` (`--published`) takes the heads the verifier found there; an anchor naming any other head is rejected, and only confirmed anchors count towards `require_anchors`. Any edit to an entry before a confirmed anchor changes that anchor's head, so it is caught. A producer who anchors after every round of settlements therefore leaves nothing editable but the final unanchored tail; `experiments/validity_audit.py` checks this by fuzzing.

**Malformed input.** The verifier treats the certificate as hostile: any missing field, wrong type, out-of-range outcome or unparseable timestamp makes it INVALID with the reason, never a crash.

## 8. Where is the edge? (`edge_map`)

Segments S_1..S_m are fixed rules that look only at information available before each event (the model's lean, the size of the favourite's price, the size of the disagreement, the period). Segment i's e-process uses only the events in S_i, which is the same as multiplying by factor 1 on the others; the membership indicator is predictable, so by section 1 (or 2) each segment's process is a test martingale under H_i: "the market is calibrated on S_i". The map reads every segment at the same fixed final time T, so each value is an e-value, and weighted e-BH (6a) controls the FDR over segments under any dependence, including the heavy overlap between segments.

Reading the segments at a time chosen after looking at the map would break this; the code reads them at the end of the data only.

## 9. An edge that starts late (`EdgeOnsetDetector`)

Let f_s^λ be the factor of section 1 for event s, and E_{j:t} = Σ_λ w_λ Π_{s=j}^t f_s^λ the e-process started at event j. The detector's statistic is M_t = Σ_{j≤t} E_{j:t} (with odds, each window divides by its own best null member, as in section 2). It alarms at τ = the first t with M_t ≥ c.

**Claim.** Under the point null H_q, E[τ] ≥ c, and for every n, P(τ ≤ n) ≤ n / c. Under the composite null H_Θ the same holds, because each window's statistic is at most its value for the true member.

**Proof.** For one λ, S_t = Σ_{j≤t} Π_{s=j}^t f_s^λ satisfies S_t = (S_{t-1} + 1) f_t^λ, so E[S_t | F_{t-1}] = S_{t-1} + 1 under H_q: S_t − t is a martingale started at 0, and so is the λ-mixture M_t − t. By optional stopping at the bounded time τ ∧ n, E[M_{τ∧n}] = E[τ ∧ n] ≤ n. On {τ ≤ n}, M_{τ∧n} ≥ c, so P(τ ≤ n) ≤ n / c. Letting n grow, if E[τ] < ∞ then E[M_τ] = E[τ] by monotone convergence of E[τ ∧ n] and Fatou on the left (M ≥ 0), so c ≤ E[τ]. With a composite null, M_t is at most the statistic built from the true member's martingale factors, which gives the same bounds. Keeping only the last W restarts drops nonnegative terms, so it keeps the bounds. ∎

With `horizon=n` the threshold is c = n / α, so the probability of any false alarm during the first n events is at most α, the same kind of guarantee as Ville's bound for the e-process from day one. The reported onset (the start of the strongest window at the alarm) is an estimate with no guarantee.

**By batch, and against several bookmakers** (`BatchEdgeOnsetDetector`, `detect`). With batches, f_k is the batch factor of 5c, 1 + u c_max D_k, which has conditional mean at most 1 under each null member given the earlier batches, whatever the dependence inside batch k. For one u and the true member, S_k = (S_{k−1} + 1) f_k gives E[S_k | earlier batches] ≤ S_{k−1} + 1, so S_k − k is a supermartingale started at 0 and the argument above (with ≤ in place of =) gives P(τ ≤ n batches) ≤ n / c. The statistic is at most the u-average of these S_k (each restart takes the minimum over members, which is at most the true member's value), so the bound holds for it. With several bookmakers, the alarm uses min_b M_t^b. Under "some book b* is calibrated", min_b M_t^b ≤ M_t^{b*} for every t, so the alarm comes no earlier than b*'s alarm and P(τ ≤ n) ≤ n / c again.

**Against the per-match hull null** (`HullOnsetDetector`, `detect(per_match=True)`). Take f_t to be the numeraire factor of section 3b for one belief (event mode) or its batch factor (batch mode). Its conditional mean is at most 1 under every distribution in H_hull, so S_t = (S_{t−1} + 1) f_t has E[S_t | F_{t−1}] ≤ S_{t−1} + 1 and S_t − t is a supermartingale started at 0; so is the average over beliefs. The argument above gives P(τ ≤ n) ≤ n / c with no path to fix: the bookmaker may re-shade every match.

## 10. What is not claimed

- The guarantees are about the null hypotheses written above, given the forecasts and odds as recorded. They say nothing about whether a certified edge will persist, or about other markets.
- Asymptotic confidence sequences are labelled as such; their coverage holds only as the sample grows. The referee uses one to call accuracy only when the gains pass Cochran's rule, n >= max(100, 25 g1^2) with g1 the sample skewness. That is a heuristic for when the normal approximation is close, not a proof; `experiments/validity_audit.py` measures it (no miss above 0.35% when it trusted the interval, against up to 76% unguarded).
- Fixed-sample tests in the batch tools (Diebold-Mariano, SPA, bootstrap) are reported for comparison and are not anytime-valid.
- The FDR statements are in expectation; a single run can contain a false certification with small probability.

## References

- Choe and Ramdas (2024). Comparing sequential forecasters. Operations Research.
- Dawid, de Rooij, Shafer, Shen, Vereshchagin and Vovk (2011). Insuring against loss of evidence in game-theoretic probability. Statistics and Probability Letters.
- Ehm, Gneiting, Jordan and Krüger (2016). Of quantiles and expectiles: consistent scoring functions, Choquet representations and forecast rankings. JRSS B.
- Henzi and Ziegel (2022). Valid sequential inference on probability forecast performance. Biometrika.
- Grünwald, de Heide and Koolen (2024). Safe testing. JRSS B.
- Larsson, Ramdas and Ruf (2024). The numeraire e-variable and reverse information projection. arXiv:2402.18810.
- Ramdas, Yang, Wainwright and Jordan (2017). Online control of the false discovery rate with decaying memory. NeurIPS.
- Schervish (1989). A general method for comparing probability assessors. Annals of Statistics.
- Shin, Ramdas and Rinaldo (2023). E-detectors: a nonparametric framework for sequential change detection. New England Journal of Statistics in Data Science.
- Ville (1939). Étude critique de la notion de collectif.
- Wang and Ramdas (2022). False discovery rate control with e-values. JRSS B.
- Wasserman, Ramdas and Balakrishnan (2020). Universal inference. PNAS.
- Waudby-Smith and Ramdas (2024). Estimating means of bounded random variables by betting. JRSS B.
- Waudby-Smith, Arnold, Wu, Wang and Ramdas (2024). Time-uniform central limit theory and asymptotic confidence sequences. Annals of Statistics.
- Xu and Ramdas (2024). Online multiple testing with e-values. AISTATS.
