"""Check the native environment, controlled prediction and actual auxiliary optimizer updates."""
from pathlib import Path
import json
import torch

from runtime import sha


def main():
    raw=Path(__file__).resolve().parent/"raw"
    def read(p):return json.loads(p.read_bytes())
    native=read(raw/"attack62-validation.json");prior=read(raw/"archetype-belief.json")
    assert native["complete"] and all(x["matched_openings"]==560 for x in prior["datasets"].values())
    for a in ("uniform","board"):
        row=prior["experiments"][a+"_to_"+a]["all_public_plays"]
        assert row["archetype"]["log_loss_delta_vs_recent24_95"][1]<0
        assert row["unconfirmed_hand"]["log_loss_delta_vs_equal_mixture_95"][1]<0
    tests=(raw/"archetype-actor-contract.log").read_text(encoding="utf8");assert tests.rstrip().endswith("OK")
    checks={}
    for mode in ("control","learned"):
        root=raw/("belief-smoke-"+mode)
        state=torch.load(root/"update-0000003.pt",map_location="cpu",weights_only=False)
        init=torch.load(root/"update-0000000.pt",map_location="cpu",weights_only=False)
        assert state["spec"]["weights_only_parent"] and state["optimizer_steps"]==6
        assert not torch.count_nonzero(init["model"]["belief.weight"])
        order=read(root/"run.json");assert read(root/"summary.json")["actor_max_weight_change"]>0
        rows=[json.loads(row) for row in (root/"updates.jsonl").read_text().splitlines()]
        norm=float(state["model"]["belief.weight"].norm())
        assert (norm>0)==(mode=="learned") and all(row["belief_eligible"]>0 for row in rows)
        checks[mode]=dict(norm=norm,actual_optimizer_steps=state["optimizer_steps"],eligible=sum(r["belief_eligible"] for r in rows),
                          params=order["parameters"],parent=state["spec"]["weights_only_parent"])
        del state,init
    left=torch.load(raw/"belief-smoke-control/update-0000000.pt",map_location="cpu",weights_only=False)
    right=torch.load(raw/"belief-smoke-learned/update-0000000.pt",map_location="cpu",weights_only=False)
    assert all(torch.equal(x,right["model"][n]) for n,x in left["model"].items())
    assert left["env"]["digest"]==right["env"]["digest"] and torch.equal(left["torch_cpu"],right["torch_cpu"])
    assert checks["control"]["params"]==checks["learned"]["params"] and checks["control"]["parent"]==checks["learned"]["parent"]
    resume=read(raw/"belief-smoke-resume/latest.json")
    assert resume["update"]==5
    result=dict(complete=True,checks=checks,identical_initial_parameters=len(left["model"]),identical_initial_env=True,
        actual_resumed_update=resume["update"],observation_source=sha(raw/"v62-runtime/src/knowledge.rs"),
        native_binding=native["binding_sha"],forecast_validation="Negative upper 95% paired bounds on full vs recent deck loss and mixed-hand vs equal-prior loss in both behavioral environments")
    tmp=raw/"belief-qualification.tmp";tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(raw/"belief-qualification.json")


if __name__=="__main__":main()
