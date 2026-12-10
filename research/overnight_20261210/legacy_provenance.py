"""Verify archived baseline metadata and enumerate the complete historical policy implementation."""
import ast
import hashlib
import json
from pathlib import Path
import urllib.request
ROOT=Path(__file__).resolve().parent
REV="193e704ad46d81c9f7e0a017cf58f722e2fd3f7a"
BASE="https://raw.githubusercontent.com/jacklee12312/SWB-RL/"+REV+"/"
def get(path):
    with urllib.request.urlopen(BASE+path,timeout=30) as r:return r.read()
def main():
    report_path="data/reports/ppo_evolve_haven_entity_action_4m_training.json"
    raw=get(report_path);report=json.loads(raw)
    details={}
    for name in ["swb/rl/policy.py","swb/rl/ppo.py","scripts/train_ppo.py"]:
        code=get(name);tree=ast.parse(code)
        local=(ROOT.parents[1]/name).read_bytes()
        normalized=lambda b:b.replace(b"\r\n",b"\n")
        item=dict(url=BASE+name,sha256=hashlib.sha256(code).hexdigest(),lines=len(code.splitlines()),matches_workspace_ignoring_crlf=normalized(local)==normalized(code))
        if name.endswith("policy.py"):
            item["classes"]={c.name:{"line":c.lineno,"to":c.end_lineno,"methods":[x.name for x in c.body if isinstance(x,ast.FunctionDef)]} for c in tree.body if isinstance(c,ast.ClassDef)}
        details[name]=item
    measured=round(report["agent_steps_per_second"]*report["elapsed_seconds"])
    data=dict(revision=REV,training_report_url=BASE+report_path,training_report_sha256=hashlib.sha256(raw).hexdigest(),
              model_parameters=report["model_parameters"],policy=report["policy_architecture"],agent_steps_per_s=report["agent_steps_per_second"],
              elapsed_seconds=report["elapsed_seconds"],archived_completed=report["completed_agent_steps"],inferred_trained_in_timed_segment=measured,
              inferred_start=report["completed_agent_steps"]-measured,hyperparameters=report["hyperparameters"],source_files=details,
              note="The archived report is a continuation. Timed learner decisions are inferred from the recorded scalar rate and elapsed time.")
    (ROOT/"raw/historical-provenance.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
if __name__=="__main__":main()
