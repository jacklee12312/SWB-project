"""Allow one fresh paired measurement after a proved transport failure before training began."""
from pathlib import Path
import json
import time

from cloud_queue import RAW,ROOT,run
from cloud_owner import meter
from memory_recovery_study import record

EXPECTED={"swb-research-1209-151715","swb-research-1209-163811","swb-research-1209-183247"}


def main():
    def read(p):return json.loads(p.read_bytes())
    contracts=[p.parent for p in RAW.glob("swb-research-*/contract.json") if read(p).get("mode")=="memory_study"]
    assert {p.name for p in contracts}==EXPECTED and all((p/"released.json").is_file() for p in contracts)
    cold=RAW/"swb-research-1209-183247"
    assert not (cold/"started.json").is_file() and not (cold/"finish.json").is_file()
    assert "Connection was lost" in (cold/"foreground.log").read_text()
    assert (RAW/"cloud-single-cell-contract.log").read_text().strip().endswith("OK")
    assert read(RAW/"cost63-validation.json")["complete"] and read(RAW/"hand61-validation.json")["complete"]
    a=meter();spent=read(ROOT/"CU_LEDGER.json")["events"][0]["account"]["balance"]-a["balance"]
    if a["active"] or a["rate"] or spent>=40 or 50-spent<24*1.35+5:
        record("staging_not_admitted",account=a,spent=spent);return
    record("single_foreground_retry",superseded=sorted(EXPECTED),account=a,spent=spent,
        reason="Paid cold preparation lost CLI connection on its second kernel invocation. First invocation had armed the timer. Replacement arms timer, transfers verified payload and trains in one foreground execution. Only this changed transport is retried.",seed=73,job_cu=3.4)
    ok=run("memory_study",RAW/"v61-runtime",3.4,retry_after=sorted(EXPECTED),max_rate=1.35)
    record("single_foreground_returned",success=ok)


if __name__=="__main__":main()
