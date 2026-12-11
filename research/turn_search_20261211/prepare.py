"""Compact, byte-verify and trace the existing 10M policy parent."""
from pathlib import Path
import torch
from experiment import save_json
from runtime import sha
ROOT=Path(__file__).resolve().parent
RAW=ROOT.parent/"overnight_20261210/raw"
PARENT=RAW/"swb-research-1209-170728/results/scale-learn/update-0001221.pt"
if __name__=="__main__":
    (ROOT/"raw").mkdir(exist_ok=True)
    cp=torch.load(PARENT,map_location="cpu",weights_only=False)
    expected="9d163fa1873aa9f8fecb4a7baeba954b64e6a6bf24059a6e399fe2c84d0e8118"
    assert sha(PARENT)==expected
    dest=ROOT/"raw/parent.pt"
    torch.save({k:cp[k] for k in ("model","spec","update")},dest)
    compact=torch.load(dest,map_location="cpu",weights_only=False)
    assert cp["model"].keys()==compact["model"].keys() and all(torch.equal(v,compact["model"][k]) for k,v in cp["model"].items())
    save_json(ROOT/"parent.json",dict(source=str(PARENT.relative_to(ROOT.parent)),sha256=expected,compact_sha256=sha(dest),
                                      compact_bytes=dest.stat().st_size,update=cp["update"],verified_tensors=len(compact["model"])))

