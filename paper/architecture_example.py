"""Extract the real attention distributions printed in the architecture figure."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aid_prepare import sha256file
from data import Images
from models import Classifier


@torch.inference_mode()
def extract_example(sample="AID/Commercial/commercial_119.jpg", head=1):
    folder = ROOT / "results" / "aid_42"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    test_set = Images(ROOT / "data", manifest, "test")
    index = test_set.paths.index(sample)
    x, truth, _ = test_set[index]
    checkpoint = folder / "consensus_42" / "consensus_validated.pt"
    fingerprint = sha256file(checkpoint)
    audit = json.loads((ROOT / "reports/final_42/verification.json").read_bytes())
    if fingerprint != audit["AID"]["checkpoint_hashes"]["consensus"]:
        raise ValueError("Checkpoint differs from the audited AID consensus model")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Classifier(state["group"], num_classes=len(manifest["classes"])).eval()
    model.load_state_dict(state["state"])
    last = model.layers[-1]
    if not 1 <= head <= last.attention.num_heads:
        raise ValueError("Head number is one-based")

    tokens = []
    with last.register_forward_pre_hook(lambda _, args: tokens.append(args[0])):
        logits = model(x.unsqueeze(0))
    sequence = tokens.pop()
    _, ordinary, corrected = last.readouts(sequence)
    attention = last.attention
    qkv = F.linear(last.norm1(sequence[0]), attention.in_proj_weight, attention.in_proj_bias)
    q, k, _ = qkv.reshape(65, 3, attention.num_heads, -1)[:, :, head - 1, :].unbind(dim=1)

    # Derive the same support independently from the full pairwise cosine matrix.
    unit_keys = F.normalize(k[1:], dim=-1)
    similarity = (unit_keys @ unit_keys.T).mean(dim=1)
    support = similarity - similarity.mean()
    scores = (q[0] @ k.T) * k.shape[-1] ** -0.5
    p = ordinary[0, head - 1, 0]
    p_corrected = corrected[0, head - 1, 0]
    torch.testing.assert_close(scores.softmax(0), p, rtol=1e-5, atol=2e-7)
    torch.testing.assert_close((scores + 4 * F.pad(support, (1, 0))).softmax(0),
                               p_corrected, rtol=1e-5, atol=2e-7)
    rgb = test_set.pixels[test_set.indices[index]].copy()
    return dict(rgb=rgb, support=support.reshape(8, 8).numpy(),
                ordinary=p[1:].reshape(8, 8).numpy(), corrected=p_corrected[1:].reshape(8, 8).numpy(),
                ordinary_cls=p[0].item(), corrected_cls=p_corrected[0].item(),
                alpha=last.consensus_mix[head - 1].clamp(0, 1).item(),
                truth=manifest["classes"][truth], prediction=manifest["classes"][logits.argmax().item()],
                sample=sample, head=head, checkpoint_sha256=fingerprint)


if __name__ == "__main__":
    torch.set_num_threads(2)
    output = Path(__file__).resolve().parent / "build" / "architecture_example.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **extract_example())
