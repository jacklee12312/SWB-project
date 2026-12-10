"""A portable rules signature accompanies new optimizer-and-episode checkpoints."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from train import engine_resume_id


class ResumeRuleContract(unittest.TestCase):
    def tree(self,root,eol):
        for name in ("src/engine/turns.rs","Cargo.toml","Cargo.lock","data/bundle.json",
                     "data/observation_queries.json","data/decks/fixtures.json"):
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(name.encode()+eol+b"contents"+eol)

    def test_same_sources_with_platform_line_endings_match(self):
        with TemporaryDirectory() as a,TemporaryDirectory() as b:
            first,second=Path(a),Path(b);self.tree(first,b"\n");self.tree(second,b"\r\n")
            self.assertEqual(engine_resume_id(first),engine_resume_id(second))

    def test_rule_change_is_detected_before_that_rule_occurs_in_play(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);self.tree(root,b"\n");old=engine_resume_id(root)
            (root/"src/engine/turns.rs").write_text("different resolution",encoding="utf-8")
            self.assertNotEqual(old,engine_resume_id(root))

    def test_new_rust_source_and_build_script_change_contract(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);self.tree(root,b"\n");base=engine_resume_id(root)
            (root/"src/keyword.rs").write_text("new supported rule",encoding="utf-8");new=engine_resume_id(root)
            self.assertNotEqual(new,base);(root/"build.rs").write_text("fn main() {}",encoding="utf-8")
            self.assertNotEqual(engine_resume_id(root),new)


if __name__=="__main__":unittest.main()
