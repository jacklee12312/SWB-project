"""Compare the trained classifier and its control on the same held-out strategic opportunities."""
import json
from pathlib import Path
import numpy as np
from mixed_portal_arena import confidence,subsets
from paired_progress import score_changes,tactical_changes
from runtime import sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def run():
    sources={}
    def read(name):
        p=RAW/(name+".json");sources[p.name]=sha(p);return json.loads(p.read_bytes())
    bc,bl=[read(f"belief-{k}-vs-board") for k in ("control","learned")]
    tc,tl=[read(f"stress-belief-{k}") for k in ("control","learned")]
    mc,ml=[read(f"mixed-portal-belief-{k}") for k in ("control","learned")]
    main,=RAW.glob("swb-research-*/results/belief-learned-vs-control.json");direct=json.loads(main.read_bytes())
    assert direct["checkpoint_sha256"]==bl["checkpoint_sha256"]==ml["checkpoint_sha"]==tl["checkpoint_sha256"]
    assert direct["opponent_sha256"]==bc["checkpoint_sha256"]==mc["checkpoint_sha"]==tc["checkpoint_sha256"]
    assert ml["binding"]==mc["binding"] and ml["board_source"]==mc["board_source"]
    def id(row):return tuple(row[x] for x in ("own","roll","level","seat","chance","composition_sha"))
    other={id(row):row["score"] for row in mc["cases"]};assert set(other)==set(map(id,ml["cases"]))
    mixtures={}
    for k,items in subsets(ml["cases"]).items():
        if k not in ("pure","novel"):continue
        b=np.array([other[id(row)] for row in items]);a=np.array([row["score"] for row in items]);delta=a-b
        mixtures[k]=dict(games=len(a),control=float(b.mean()),learned=float(a.mean()),delta=float(delta.mean()),paired_95=confidence(items,delta),
                         improved=int((delta>0).sum()),declined=int((delta<0).sum()))
    atomic_json(RAW/"belief-strategy-transfer.json",dict(direct=dict(file=main.relative_to(RAW).as_posix(),score=direct["score"],ci=direct["paired_95_interval"]),
        archived_arena_binding=ml["binding"],board=score_changes(bc,bl),tactics=tactical_changes(tc,tl),mixtures=mixtures,sources=sources,
        scope="Paid direct head-to-head uses the shared corrected training rules. Secondary fixtures (aligned with earlier runs) use the frozen v6.2 evaluation environment. Opportunity differences use the same two trained weight files. Tactical family cases fixed, no new seed-level inference from those counts."))


if __name__=="__main__":run()
