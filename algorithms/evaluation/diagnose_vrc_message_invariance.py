"""Offline invariance test: v4 checkpoint, full vs shuffled message tensors."""
import os, sys
import numpy as np
import torch

sys.path.insert(0, "/home/kemove/devdata1/gsb/citypulse-v2x-sim")
import algorithms.coslight.controller as C

R = "/home/kemove/devdata1/gsb/citypulse-v2x-sim/algorithms/evaluation/runs/vrc_m0_dev"
CKPT = "/home/kemove/devdata1/gsb/citypulse-v2x-sim/algorithms/coslight/runs/vrc/step_b_v4/final.pt"

def load_probe(name):
    files = sorted(__import__("glob").glob(os.path.join(R, f"probe_step_b_v4_{name}_dt10", "*.npz")))
    recs = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        recs.append({k: z[k] for k in z.files})
    return recs

def build_model():
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    meta = ck["model_config"]
    model = C.CoSLightNetwork(
        num_agents=meta.get("num_agents", 20),
        obs_dim=meta.get("obs_dim", 201),
        act_dim=meta.get("act_dim", 4),
        top_k=meta.get("top_k", 5),
    )
    inc = model.load_state_dict(ck["model_state_dict"], strict=False)
    model.use_legacy_collaboration = False
    model.use_learned_topk_collaboration = True
    model.use_vrc_collaboration = True
    model.use_phase_collab_context = False
    model.use_collab_gate = True
    model.use_pressure_prior = True
    model.use_local_actor_encoder = True
    model.pressure_prior_scale = float(meta.get("pressure_prior_scale", 1.0))
    model.eval()
    return model, inc, meta

def to_t(x):
    return torch.from_numpy(np.asarray(x)).float()

def stage_compare(model, d, rec):
    st = float(np.asarray(rec["simulation_time"]).reshape(-1)[d])
    obs = to_t(rec["observations"][d]).unsqueeze(0)
    mf = rec["message_features"][d]; age = rec["message_age"][d]; delay = rec["message_delay"][d]
    cm = rec["candidate_mask"][d]
    encoded = model.encode(obs)
    t_mf, t_age, t_delay = to_t(mf).unsqueeze(0), to_t(age).unsqueeze(0), to_t(delay).unsqueeze(0)
    t_cm = torch.from_numpy(cm).unsqueeze(0)
    logits_full = model.vrc_collaboration_logits(encoded, t_mf, t_age, t_delay, t_cm)
    coll_full, _, _ = model.select_collaborators(logits_full, deterministic=True, candidate_mask=t_cm)
    ctx_full = model.selected_collaborator_context(encoded, coll_full, t_mf, t_age, t_delay)
    aux_full = C.compute_collaborator_gate_aux(coll_full, t_age, t_delay, t_cm, model.num_agents)
    bias_full = model.collab_bias(ctx_full)
    gate_full = torch.sigmoid(model.collab_gate(torch.cat((encoded, ctx_full, aux_full), dim=-1)))

    C._vrc_shuffle_seed = 42
    tensors = {"candidate_mask": cm, "message_features": mf, "message_age": age, "message_delay": delay}
    sh = C._vrc_shuffle_message_sources(tensors, st)
    smf, sage, sdelay, scm = sh["message_features"], sh["message_age"], sh["message_delay"], sh["candidate_mask"]
    t_smf, t_sage, t_sdelay = to_t(smf).unsqueeze(0), to_t(sage).unsqueeze(0), to_t(sdelay).unsqueeze(0)
    t_scm = torch.from_numpy(scm).unsqueeze(0)
    logits_sh = model.vrc_collaboration_logits(encoded, t_smf, t_sage, t_sdelay, t_scm)
    coll_sh, _, _ = model.select_collaborators(logits_sh, deterministic=True, candidate_mask=t_scm)
    ctx_sh = model.selected_collaborator_context(encoded, coll_sh, t_smf, t_sage, t_sdelay)
    aux_sh = C.compute_collaborator_gate_aux(coll_sh, t_sage, t_sdelay, t_scm, model.num_agents)
    bias_sh = model.collab_bias(ctx_sh)
    gate_sh = torch.sigmoid(model.collab_gate(torch.cat((encoded, ctx_sh, aux_sh), dim=-1)))

    def stats(a, b, name):
        a = a.detach().float(); b = b.detach().float()
        diff = (a - b).abs()
        return f"{name}: maxabs={diff.max().item():.6g} meanabs={diff.mean().item():.6g}"

    out = [f"dec={d} sim_time={st}"]
    out.append("coll_indices_equal=" + str(bool(torch.equal(coll_full, coll_sh))) +
               " full=" + str(coll_full[0, 0].tolist()) + " sh=" + str(coll_sh[0, 0].tolist()))
    out.append(stats(ctx_full, ctx_sh, "context"))
    out.append(stats(bias_full, bias_sh, "bias"))
    out.append(stats(gate_full, gate_sh, "gate"))
    out.append(stats(bias_full * gate_full, bias_sh * gate_sh, "bias*gate"))
    return "\n".join(out)

def main():
    recs = load_probe("full")
    model, inc, meta = build_model()
    print("load incompatible:", inc)
    print("use_collab_gate:", model.use_collab_gate, "pressure_prior_scale:", model.pressure_prior_scale)
    for seed_idx in [0, 4, 7]:
        rec = recs[seed_idx]
        n = int(np.asarray(rec["simulation_time"]).reshape(-1).shape[0])
        print(f"=== seed record {seed_idx} n_dec={n} ===")
        for d in [0, 1, 5, 20]:
            print(stage_compare(model, d, rec))

if __name__ == "__main__":
    main()
