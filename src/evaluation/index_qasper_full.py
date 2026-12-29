"""Build all nonempty paper shards and preserve the measured run separately."""
import time
START = time.perf_counter()

import json
import platform
import resource
import sys
from collections import Counter
from importlib.metadata import version

if __package__:
    from . import index_qasper as ix
else:
    import index_qasper as ix


def main():
    pilot = json.loads((ix.REPORT / "indexing.json").read_text())
    path, tok = ix.local_model()
    weights = ix.sha(path / "model.safetensors")
    versions = {name: version(name) for name in pilot["versions"]}
    ix.require(ix.CONFIG == pilot["config"] and weights == pilot["weights_sha256"]
               and versions == pilot["versions"], "pilot configuration drift")
    model = None
    setup = inference = 0.0

    def encode(items):
        nonlocal model, setup, inference
        if model is None:
            t = time.perf_counter()
            model = ix.Encoder(path, tok, pilot["batch_size"])
            ix.require(model.device == pilot["device"], "pilot device changed")
            setup = time.perf_counter() - t
        t = time.perf_counter()
        x = model(items)
        inference += time.perf_counter() - t
        return x

    splits, seen = {}, set()
    for split, expected in ix.PREP["splits"].items():
        t = time.perf_counter()
        counts = Counter(built=0, cached=0)
        for i, (pid, rows) in enumerate(ix.papers(split), 1):
            ix.require(pid not in seen, pid)
            seen.add(pid)
            items = ix.units(rows, tok)
            status = ix.build(ix.OUT, split, pid, items, encode)
            counts[status] += 1
            counts[status + "_units"] += len(items)
            counts["paragraphs"] += len(rows)
            if i % 50 == 0 or i == 20:
                print(split, i, dict(counts), round(time.perf_counter()-START, 2), flush=True)
        ix.require(counts["paragraphs"] == expected["paragraphs"], split)
        splits[split] = dict(counts, seconds=time.perf_counter()-t)
        print(split, splits[split], flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    receipt = dict(splits=splits, config=ix.CONFIG, weights_sha256=weights, versions=versions,
                   device=model.device if model else None, batch_size=pilot["batch_size"],
                   python=platform.python_version(), platform=platform.platform(),
                   peak_rss_bytes=peak if sys.platform == "darwin" else peak*1024,
                   seconds=dict(total=time.perf_counter()-START, setup=setup, inference=inference))
    target = ix.OUT / ("full-build.json" if model else "full-resume.json")
    target.write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt["seconds"])


if __name__ == "__main__":
    main()
