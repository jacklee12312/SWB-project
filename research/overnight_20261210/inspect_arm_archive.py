"""Check Mach-O object headers inside the cross-compiled Rust archive."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


def inspect(path):
    tally=Counter()
    records=[]
    with path.open("rb") as f:
        assert f.read(8)==b"!<arch>\n"
        while header:=f.read(60):
            assert len(header)==60 and header[58:60]==b"`\n"
            size=int(header[48:58])
            start=f.tell()
            name=header[:16].decode("ascii").strip()
            if name.startswith("#1/"):
                n=int(name[3:])
                name=f.read(n).rstrip(b"\0").decode("utf8")
            magic=f.read(16)
            if len(magic)==16 and magic[:4]==bytes.fromhex("cffaedfe"):
                _,cpu,subtype,kind=struct.unpack("<4I",magic)
                tally[cpu,kind]+=1
                if len(records)<4:
                    records.append(dict(member=name,cpu_type=hex(cpu),subtype=subtype,filetype=kind))
            f.seek(start+size+(size%2))
    assert tally and set(tally)=={(0x0100000c,1)}, tally
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    return dict(target="aarch64-apple-darwin",host="x86_64-pc-windows-msvc",configuration="debug, python feature, rlib",
                archive=path.name,size=path.stat().st_size,sha256=digest,arm64_macho_relocatable_objects=sum(tally.values()),
                examples=records,scope="Rust/PyO3/NumPy code generated into Mach-O ARM64 relocatables. Linking a macOS Python extension, importing on a Mac, MPS and speed require a real macOS test.")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("path",type=Path);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();result=inspect(args.path)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
