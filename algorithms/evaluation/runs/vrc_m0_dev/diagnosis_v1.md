# VRC real-V2X probe 诊断（66501-66508）

- argmax flip rate (Full vs NoCollab): `0.5084`
- fresh message age mean: `0.9900` (TTL=10.0s; >0.9 → 消息陈旧)
- age>0.9 占比: `1.0000`
- 投递延迟 mean/max: `0.0100` / `0.0150` s

## Findings
- F1: full vs nocollab argmax flip rate ~50% (collaboration changes half of all decisions).
- F2: fresh SPaT messages have normalized age ~0.99 at every decision step (9.9s of TTL=10s), i.e. the newest delivered message is always ~10s old.
- F3: root cause is decision/delivery ordering: controller.step() decides first, then _vrc_step -> hub.ingest_step advances delivery. With a 15s joint decision interval and 5s SPaT cadence, the decision always observes the message delivered ~10s earlier (one 5s cycle later than the newest available).
- F4: frozen spec requires SPaT=5s freshness benefit; the implementation never delivers it at decision time (effective observed cadence at decision = 15s, phase-offset).
- F5: training (step_b) used the same real wiring, so the model learned from stale messages; collaboration logits are therefore driven by outdated neighbor states.

## Recommendations
- R1: fix delivery ordering (advance/ingest before policy_tensors) so decisions see <=5s-old SPaT, then re-run three-line dev comparison; do not tune alpha before this fix.
- R2: add collaborator-selection (Top-K ids) to probe output for v2 to measure selection churn.
- R3: run ideal-delivery and shuffle-message ablations after R1 to separate staleness from mechanism.
- R4: keep NoCollab as causal control; current stale-collaboration explanation is consistent with Full<NoCollab but does not explain NoCollab<senior (separate diagnosis).
