"""Load a released IntPhys v3 readout head (readouts/events_physion_depth/intphys/<row>/head_weights/...pt)
into a FittedProbe, exactly as the weight-verification path of run_readout_v3.py does.

Usage (Python):  from load_head import load_probe; probe = load_probe(path, device="cpu"); logits = probe.predict(x)
x must be the fold's features at the selected (layer, sigma, pool) in the layout produced by the readout_v3 data loader.
CLI:  python load_head.py <head.pt> [...]   prints the candidate (layer/sigma/pool/hyper-parameters) and the probe type."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))


def load_probe(path, device="cpu"):
    import torch
    from mass_probe.intphys.readout_v3.heads import HeadConfig, make_head
    from mass_probe.intphys.readout_v3.preprocess import FoldPreprocessor
    from mass_probe.intphys.readout_v3.training import FittedProbe, TrainConfig
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sd = payload["probe"]
    cfgd = dict(sd["config"])
    head = HeadConfig(**cfgd.pop("head"))
    cfg = TrainConfig(head=head, **cfgd)
    prep = FoldPreprocessor()
    ps = sd["preprocessor"]
    dev = torch.device(device)
    prep.device = dev
    prep.deadline_monotonic = None
    for k in ("mean", "scale", "components", "pca_mean"):
        setattr(prep, k, None if ps[k] is None else ps[k].to(dev))
    for k in ("input_dim", "output_dim", "pca_solver", "spatial_mean", "temporal_mean"):
        setattr(prep, k, ps[k])
    if sd["beta"] is not None:
        probe = FittedProbe(prep, cfg, dev, beta=sd["beta"].to(dev))
    else:
        model = make_head(prep.output_dim, head, time_steps=sd["time_steps"]).to(dev)
        model.load_state_dict(sd["model"])
        probe = FittedProbe(prep, cfg, dev, model=model)
    return probe, payload


if __name__ == "__main__":
    for p in sys.argv[1:]:
        probe, payload = load_probe(p)
        kind = "linear (beta)" if probe.beta is not None else type(probe.model).__name__
        print(Path(p).name, payload["identity"]["head"], payload["candidate"], kind, "input_dim", probe.preprocessor.input_dim)
