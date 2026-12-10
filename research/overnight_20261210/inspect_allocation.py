"""Read-only recovery diagnostics. Emits only allowlisted counters and HTTP/error codes."""
import argparse,json
from pathlib import Path
from tempfile import TemporaryDirectory
from cloud_owner import ContentsClient, state, meter, now, atomic
def main(name,out):
    account=meter();result={"utc":now(),"account":account,"files":{}}
    try:client=ContentsClient(state.get_session(name))
    except Exception as error:
        result["client_error"]=type(error).__name__;atomic(out,result);return
    with TemporaryDirectory() as scratch:
        dst=Path(scratch)/"probe"
        for prefix in ("","content/"):
            for remote in ("swb-research-marker","swb-overnight-index.json","swb-overnight/finish.json","swb-overnight/results/learn/updates.jsonl"):
                key=prefix+remote
                try:
                    client.download(key,str(dst));data=dst.read_bytes();r={"bytes":len(data)}
                    if remote.endswith("index.json"):
                        k=json.loads(data);r.update(updated=k["time"],nfiles=len(k["files"]))
                    elif remote.endswith("finish.json"):r["exit"]=json.loads(data)["code"]
                    elif remote.endswith("jsonl"):
                        last=json.loads(data.splitlines()[-1]);r.update(update=last["update"],updated=last["utc"])
                    result["files"][key]=r
                except Exception as error:
                    response=getattr(error,"response",None)
                    result["files"][key]={"error":type(error).__name__,"status":getattr(response,"status_code",None)}
    result["completed"]=now();atomic(out,result)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("out",type=Path);a=p.parse_args();main(a.name,a.out)
