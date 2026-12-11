"""Compare unrelated legacy-suite failures to the recorded pre-study baseline, by full test name."""
import json
from pathlib import Path
import re
from hashlib import sha256
ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
def failures(path):
    s=path.read_text(encoding="utf8",errors="replace")
    return sorted(re.findall(r"^(FAIL|ERROR): (.+)$",s,re.M)),re.search(r"Ran (\d+) tests",s).group(1)
def main():
    old=ROOT.parent/"overnight_20261210/raw/legacy-unittest.log";new=RAW/"root-tests-venv.log"
    before,n=failures(old);after,m=failures(new)
    summary=dict(previous_tests=int(n),current_tests=int(m),same_failure_names=before==after,added=sorted(set(after)-set(before)),
                 resolved=sorted(set(before)-set(after)),errors=sum(t=="ERROR" for t,name in after),failures=sum(t=="FAIL" for t,name in after),
                 current_sha=sha256(new.read_bytes()).hexdigest(),baseline_sha=sha256(old.read_bytes()).hexdigest(),
                 full_failure_names=after,root_smoke=(RAW/"selfplay-venv.log").read_text().splitlines()[-1])
    (RAW/"repository-verification.json").write_text(json.dumps(summary,indent=2)+"\n")
    print({k:v for k,v in summary.items() if k in ("previous_tests","current_tests","same_failure_names","added","resolved","errors","failures")})
if __name__=="__main__":main()

