"""Re-evaluate recorded T4 matches on CPU with identical checkpoints, decks, seeds, and seats."""
import json
from pathlib import Path

from learning_watch import RAW, arena
from train import atomic_json


def read(path):
    return json.loads(path.read_bytes())


def compare(left,right):
    same=("seed","agent_policy","checkpoint_sha256","opponent_sha256","anti_loop","deck_names","paired_scenarios")
    assert all(left[k]==right[k] for k in same)
    def keyed(cases):
        rows={(r["deck_a"],r["deck_b"],r["seed"],r["agent_seat"]):r for r in cases}
        assert len(rows)==len(cases)
        return rows
    gpu,cpu=keyed(left["cases"]),keyed(right["cases"])
    assert gpu.keys()==cpu.keys()
    score=sum(gpu[k]["score"]!=cpu[k]["score"] for k in gpu)
    duration=sum(gpu[k]["steps"]!=cpu[k]["steps"] for k in gpu)
    both=sum(gpu[k]["score"]==cpu[k]["score"] and gpu[k]["steps"]==cpu[k]["steps"] for k in gpu)
    return dict(games=len(gpu),gpu_torch=left["torch"],cpu_torch=right["torch"],gpu_score=left["score"],
                cpu_score=right["score"],score_delta=right["score"]-left["score"],
                games_different_outcome=score,games_different_event_count=duration,
                games_agree_on_both=both,checkpoint_sha=left["checkpoint_sha256"],seed=left["seed"],
                examples=[dict(case=k,gpu=dict(score=gpu[k]["score"],steps=gpu[k]["steps"]),
                               cpu=dict(score=cpu[k]["score"],steps=cpu[k]["steps"])) for k in sorted(gpu)
                          if gpu[k]["score"]!=cpu[k]["score"] or gpu[k]["steps"]!=cpu[k]["steps"]][:6])


if __name__=="__main__":
    source=RAW/"swb-research-1209-143502/results"
    target=source/"study-remaining/update-0000128.pt"
    result=[]
    for label,opponent in (("remaining-vs-face","face"),("remaining-vs-initial-deck",source/"study-initial/update-0000128.pt")):
        name="platform-cpu-"+label
        arena(name,target,opponent,4,9103871,"validation-runtime")
        local=RAW/(name+".json")
        if not local.exists():
            continue
        row=compare(read(source/(label+".json")),read(local))
        result.append(dict(label=label,source_gpu=(source/(label+".json")).relative_to(RAW.parent).as_posix(),
                           source_cpu=local.relative_to(RAW.parent).as_posix(),**row))
        atomic_json(RAW/"arena-platform-parity.json",dict(arms=result,complete=len(result)==2,
                    scope="Compare terminal score and decision count on each identical chance seed and seat, Windows CPU versus Colab T4 greedy FP32. Matching these two signatures does not prove intermediate action-by-action identity. Device, operating system and PyTorch versions all differ."))
