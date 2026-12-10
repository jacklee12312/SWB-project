"""Recover an in-flight job with the CLI's refreshed session credential and reconcile with its original owner."""
import json,sys,time
from pathlib import Path
from tempfile import TemporaryDirectory
from cloud_owner import ContentsClient, state, meter, now, atomic, retrieve

def main(name):
    root=Path(__file__).resolve().parent/"raw"/name
    end=min(time.time()+480,json.loads((root/"contract.json").read_bytes())["deadline"]-40)
    receipts=[];seen={}
    with TemporaryDirectory() as temp:
        tmp=Path(temp)
        while time.time()<end:
            active=state.get_session(name,ignore_missing_session=True)
            if not active:raise RuntimeError("The assignment is absent after authenticated refresh")
            client=ContentsClient(active);prefix=None
            for choice in ("","content/"):
                try:
                    client.download(choice+"swb-research-marker",str(tmp/"marker"))
                    if (tmp/"marker").read_text()=="ready":prefix=choice;break
                except FileNotFoundError:continue
            if prefix is None:raise RuntimeError("Refreshed connection has no job marker")
            client.download(prefix+"swb-overnight-index.json",str(tmp/"index.json"))
            data=json.loads((tmp/"index.json").read_bytes())
            for entry in sorted(data["files"],key=lambda x:(x["path"].endswith(".pt"),x["path"])):
                path=entry["path"]
                if seen.get(path)==entry["size"]:continue
                retrieve(client,prefix,root,entry);seen[path]=entry["size"]
            try:client.download(prefix+"swb-overnight/finish.json",str(tmp/"finish.json"))
            except FileNotFoundError:
                time.sleep(12);continue
            finish=json.loads((tmp/"finish.json").read_bytes())
            durable=sorted((root/"results/learn").glob("update-*.pt"))
            if finish["code"]!=0 or not (root/"results/learn/summary.json").exists() or not durable or durable[-1].name!="update-0000512.pt":
                raise RuntimeError("Incomplete recovered pilot")
            receipts=[dict(path=k,size=v) for k,v in sorted(seen.items())]
            atomic(root/"recovery-receipt.json",dict(utc=now(),account=meter(),files=receipts,finish=finish,checkpoint=durable[-1].name))
            atomic(root/"finish.json",finish)
            client.download(prefix+"swb-overnight/work.log",str(root/"work.log"))
            # The original allocation owner performs and verifies release on seeing this signal.
            (root/"terminate").touch();return
    raise TimeoutError("Recovery exceeded the bounded attempt")
if __name__=="__main__":main(sys.argv[1])
