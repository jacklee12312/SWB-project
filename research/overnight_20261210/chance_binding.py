"""Build a laboratory-only Game clone that varies the engine's future chance tape."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

LAB=Path(__file__).resolve().parent
SOURCE=LAB/"raw/pov8-runtime"
DEST=LAB/"raw/chance8-runtime"
ANCHOR="""    fn clone_game(&self) -> Game {
        self.clone()
    }"""
ADDITION="""

    /// Offline counterfactual. All physical state, knowledge, masks and past actions are cloned.
    /// The only change is the engine-owned RNG used by unresolved chance events in the future.
    fn diagnostic_future_chance_clone(&self, seed: u64) -> Game {
        let mut next = self.clone();
        next.env.core.rng.seed(seed);
        next
    }"""


def generate():
    checked=json.loads((LAB/"raw/pov8-validation.json").read_bytes())
    assert checked["complete"] and hashlib.sha256((SOURCE/"python/swb_core.pyd").read_bytes()).hexdigest()==checked["binding"]
    DEST.mkdir(exist_ok=False)
    for path in ("src","tests","examples","tools","data"):shutil.copytree(SOURCE/path,DEST/path)
    for path in ("Cargo.toml","Cargo.lock"):shutil.copy2(SOURCE/path,DEST/path)
    (DEST/"python").mkdir()
    original=(SOURCE/"src/py.rs").read_text(encoding="utf8")
    assert original.count(ANCHOR)==1
    (DEST/"src/py.rs").write_text(original.replace(ANCHOR,ANCHOR+ADDITION),encoding="utf8")
    print("One diagnostic method added. Production source and immutable parent are untouched.")


if __name__=="__main__":generate()
