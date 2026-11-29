---
name: icml-teb-manuscript
description: "User's ICML 2027 draft on quantile prediction for many small groups (TEB); versions, deadline, where the v0.5 roadmap and exploration results live, and what is still unconfirmed"
metadata:
  node_type: memory
  type: project
  originSessionId: 00323646-cde8-4886-86a5-4609e04ff341
  modified: 2026-11-29T10:54:23.672Z
---

The user is preparing an ICML submission on quantile random effects for many small groups. The method so far is TEB (tempered empirical Bayes): ALD working likelihood, Gaussian random intercept, exact posterior as a mixture of truncated normals.

**Deadline:** ICML 2027 abstract 2027-01-14, full paper 2027-01-22 (AoE), as listed on icml.cc's 2027 reciprocal-reviewing page on 2026-11-29. The call for papers was not yet posted then, so re-check.

**Versions:**
- **v0.3** (2026-11-28): `manuscript_actual.pdf`. Scored 4/10 in the 2026-11-28 review.
- **v0.4** (2026-11-29): `paper/` (`main.tex`, `references.bib`) and `docs/CAMBIOS_v04.md`. Section 5 has only TODO placeholders. Code in `prototypes/teb_v04_codigo/`; the checks of `validation/` stayed on the original machine.
- **v0.5 direction** (proposed by me on 2026-11-29, not yet accepted by the user): `docs/HOJA_DE_RUTA.md` (roadmap, results tables, week plan, checkpoint on 2026-12-20), `docs/teorema_dos_extremos.tex` (new theorem with proof), `prototypes/codigo/`, `prototypes/resultados/`. Read the roadmap before doing anything on this project.

- **Code for weeks 1–3 of the roadmap** (written 2026-11-29): the repository root — package `teb/` (v0.4 core plus `family.py`, `pipeline.py`, `mshot.py`, `blackbox.py`, `datasets.py`), `experiments/` (simulation, m-shot real data, black-box baselines, aggregation with the checkpoint verdict), `tests/`, `run_all.sh`, `docs/CODIGO.md`. **It has never been executed**: the user asked me not to run it because they will run it on another machine; only syntax and cross-module imports were checked statically. Expect first-run errors, mostly in `blackbox.py`, `aggregate.py` and the untested dataset presets; the README lists which parts derive from prototypes that did run.

**What the user said on 2026-11-29:** they have "absolute freedom" to change theorems, the idea, or the formulation; what they want is help finding results that make the paper interesting for ICML. The user also accepted the roadmap's week plan enough to ask for all its code (weeks 1–3).

**The v0.5 idea in three lines (details and numbers are in the roadmap):**
- The ALD posterior mean is a family that runs from the order statistic (σ → 0) to the shrunken mean / BLUP (s → ∞ with s/σ fixed); real data ask for hockey-stick rules in between.
- Train the family's three hyperparameters per group-size class by leave-one-out pinball loss, then one conformal offset per size.
- Evaluate with an "m-shot" protocol (predict one row of a group from m others), whose coverage guarantee needs no assumption on group sizes.

**Correction to keep in mind:** my 2026-11-29 review said a calibrated BLUP or two-step beats TEB. That holds only in the paper's simulation (location-shift designs). On real data (the user's `vehicles.csv`, Rossmann, a public Airbnb proxy) BLUP is the weakest serious method, and TEB v0.4 is uneven. The fixed part matters a lot: with a pooled quantile regression instead of the paper's EB fit, TEB looked 3–6 points worse.

**Still unverified:** prototype only (one fold assignment on real data, 2 simulation replicates); my own implementations of BLUP / two-step; no GPBoost, neural-embedding or GBDT baselines yet; Airbnb is a proxy, not the paper's data; nobody else has read the new proof.

**Other open items from v0.4:** bib entries were written from memory; official ICML `.sty`; `diagnostics.informative_size` has an invalid within-SD test; `teb/core.py` posterior mean loses precision when s²/σ ≳ 1e4.

References found for the related work are in [[teb-related-work-references]]. See also [[user-review-preferences]].
