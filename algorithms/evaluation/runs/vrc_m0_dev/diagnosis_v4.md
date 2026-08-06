# VRC real-V2X probe 诊断（66501-66508）

- argmax flip rate (Full vs NoCollab): `0.4794`
- fresh message age mean: `0.5106` (TTL=10.0s; >0.9 → 消息陈旧)
- age>0.9 占比: `0.0412`
- 投递延迟 mean/max: `0.0100` / `0.0150` s

## Findings
- F1: full vs nocollab argmax flip rate 0.4794 (collaboration changes 47.9% of decisions).
- F2: decision-time fresh SPaT age mean 0.5106 (TTL=10.0s), age>0.9 frac 0.0412; ordering fixed, decisions now see <=5s-old SPaT.
- F3: delivery delay mean/max 0.0100/0.0150 s (frozen 100±50ms budget); freshness benefit is now delivered at decision time.
- F4: candidate set: mean 17.59/19 neighbors, zero-candidate agent-steps 42 (0.0131).
- F5: interpretation requires pairing with traffic metrics: if Full<NoCollab persists with fresh messages, the model (trained under stale wiring) is OOD and must be retrained with the fixed ordering before judging the mechanism.

## Recommendations
- R1: fix delivery ordering (advance/ingest before policy_tensors) so decisions see <=5s-old SPaT, then re-run three-line dev comparison; do not tune alpha before this fix.
- R2: add collaborator-selection (Top-K ids) to probe output for v2 to measure selection churn.
- R3: run ideal-delivery and shuffle-message ablations after R1 to separate staleness from mechanism.
- R4: keep NoCollab as causal control; current stale-collaboration explanation is consistent with Full<NoCollab but does not explain NoCollab<senior (separate diagnosis).
