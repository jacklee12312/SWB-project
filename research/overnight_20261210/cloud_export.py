"""Export checkpoints in immutable chunks supported by Colab's notebook Contents API."""
import hashlib
import os
from pathlib import Path

def publish(path, output):
    export = output / ".export" / path.relative_to(output)
    export.mkdir(parents=True, exist_ok=True)
    chunks = []
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(4 * 1024 * 1024):
            part = export / f"{len(chunks):04d}.bin"
            tmp = part.with_suffix(".tmp")
            tmp.write_bytes(block)
            os.replace(tmp, part)
            digest.update(block)
            chunks.append({"path": part.relative_to(output).as_posix(), "sha256": hashlib.sha256(block).hexdigest()})
    return {"sha256": digest.hexdigest(), "chunks": chunks}
