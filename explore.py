"""Build an offline viewer without embedding images, ground truth or weights."""
import json
from pathlib import Path

from analysis import groups, read, run


def build(data, out):
    frames, _, speed, _ = run(data, out)
    candidates = groups(read(data / "candidates.csv"), "frame", "model")
    samples = {}
    for row in frames:
        i, model = row["frame"], row["model"]
        block = sorted(candidates[str(i), model], key=lambda r: int(r["mode"]))
        scores = [float(r["score"]) for r in block]
        errors = [[float(r[f"err_{j}"]) for j in range(1, 7)] for r in block]
        frame = samples.setdefault(i, dict(scene=row["scene"], probes={}))
        chosen = block[row["selected"]]
        frame[model] = dict(scores=scores, errors=errors, selected=row["selected"], best=row["best"],
                            dx=float(chosen["end_dx"]), dy=float(chosen["end_dy"]))
    for r in speed:
        block = samples[int(r["frame"])]["probes"].setdefault(r["seed"], {})
        block[r["case"]] = [float(r[k]) for k in ("cached_mps", "anchor_mps", "end_m", "base_mode", "mode")]
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    payload = json.dumps(samples, allow_nan=False).replace("<", r"\u003c")
    (out / "explorer.html").write_text(template.replace("/*DATA*/{}", payload), encoding="utf8")


if __name__ == "__main__":
    build(Path("data"), Path("outputs"))
    print("Open outputs/explorer.html in a browser")
