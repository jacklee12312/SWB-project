"""Verify the research delivery and independently recorded resource closeout."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote
from zipfile import ZipFile

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
FILES=("PLAN.md","RESEARCH_LOG.md","OBSERVATION_SPEC.md","ARCHITECTURE.md","BENCHMARKS.json","CU_LEDGER.json",
       "EXPERIMENTS.md","FINAL_REPORT.md","NEXT_STEPS.md")


def sha(path):
    with path.open("rb") as handle:return hashlib.file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def tail_summary(path):
    content=path.read_text(encoding="utf-8-sig",errors="replace")
    return [x for x in content.splitlines() if re.match(r"^(Ran \d+ tests|FAILED \(|OK\s*$)",x)][-2:]


def inspect(final,worktree):
    documents={};urls=0;links=0;targets=set()
    for name in FILES:
        p=LAB/name
        assert p.stat().st_size>50,name
        documents[name]={"bytes":p.stat().st_size,"sha256":sha(p)}
        if p.suffix==".md":
            for t in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf-8")):
                if t.startswith(("http://","https://","mailto:")):
                    urls+=1;continue
                if t.startswith("#"):continue
                target=(p.parent/unquote(t.strip("<>").split("#")[0])).resolve()
                assert target.exists(),(name,t)
                targets.add(str(target));links+=1
    checks=read(RAW/"patch-verification.json")
    for snapshot,row in checks.items():
        path=LAB/"engine"/snapshot;manifest=read(path/"manifest.json")
        assert row["applies_cleanly"] and row["base"]==manifest["base"]
        assert row["sha256"]==manifest["patch_sha256"]==sha(path/"core.patch")
    native=read(RAW/"pov9-validation.json")
    assert native["coverage"]==dict(cards=156,scenarios=270,executions=732)
    assert native["complete"] and native["version"]==9 and native["hidden_pairs"]==1176
    assert (native["rust_passed"],native["python_passed"],native["trainer_passed"])==(66,74,15)
    native_hash=sha(RAW/"pov9-runtime/python/swb_core.pyd")
    assert native_hash==native["binding"]
    latest="pov91" if (RAW/"pov91-validation.json").exists() else "pov9"
    if latest=="pov91":
        fix=read(RAW/"pov91-validation.json")
        assert fix["complete"] and fix["coverage"]==native["coverage"] and fix["games"]==native["games"]
        assert (fix["rust_passed"],fix["python_passed"],fix["trainer_passed"])==(66,76,15)
        assert read(RAW/"pov9-private-menu-before.json")["leaked_mid_menu"]==8
        assert read(RAW/"pov91-private-menu.json")["leaked_mid_menu"]==0
        native_hash=sha(RAW/"pov91-runtime/python/swb_core.pyd");assert native_hash==fix["binding"]
        sources=read(LAB/"engine/pov-v91/manifest.json")["files"]
        for name,expected_source in sources.items():
            assert sha(RAW/"pov91-runtime"/name)==expected_source,name
            if worktree:assert sha(worktree/name)==expected_source,name
    assert read(RAW/"pov9-parity.json")["paired_observation_mask_seat_reward_mismatches"]==0
    assert read(RAW/"pov9-parity.json")["games"]==1001
    assert read(RAW/"live-zone-guarantees.json")["counts"]["game_pairs"]==196
    assert read(RAW/"redraw-response-verification.json")["mismatches"]==0
    assert tail_summary(RAW/"research-full-v9.log")[-1]=="OK"
    research_suite=tail_summary(RAW/"research-closeout-suite.log")
    suite_body=(RAW/"research-closeout-suite.log").read_text(encoding="utf-8-sig")
    assert research_suite[-1]=="OK" and int(research_suite[0].split()[1])>=63
    assert "test_replacing_pilot_against_fixed_policy_preserves_chance_pairing" in suite_body
    installed=None
    if worktree:
        installed=sha(worktree/"python/swb_core.pyd")
        if final:
            assert read(RAW/(latest+"-default-binding.json"))["sha256"]==native_hash==installed
            worktree_suite=tail_summary(RAW/(latest+"-worktree-all-python.log"))
            expected=76 if latest=="pov91" else 74
            assert worktree_suite[-1]=="OK" and worktree_suite[0].startswith(f"Ran {expected} tests")
    path,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    expected=read(RAW/"scale-10m-vs-parent.json")["checkpoint_sha256"]
    assert sha(path)==expected and read(path.parent/"latest.json")["decisions"]==10002432
    with ZipFile(path) as archive:
        assert archive.testzip() is None
    migration=read(RAW/"migration-10m-v9-qualification.json")
    assert migration["complete"] and migration["exact_cpu_continuation"] and migration["parent_sha256"]==expected
    assert sha(LAB/migration["checkpoint"])==migration["checkpoint_sha256"]
    latest_migration=RAW/"migration-10m-v91-qualification.json"
    if latest_migration.exists():
        migration=read(latest_migration)
        assert migration["complete"] and migration["exact_cpu_continuation"] and migration["parent_sha256"]==expected
        assert sha(LAB/migration["checkpoint"])==migration["checkpoint_sha256"]
    cross=read(RAW/"cross-gpu-restoration.json") if (RAW/"cross-gpu-restoration.json").exists() else {}
    if cross.get("complete"):
        assert cross["newer_coordinate"]==10010624 and cross["optimizer_steps"]==32
        assert sha(LAB/cross["new_checkpoint"])==cross["checkpoint_sha256"]
    ledger=read(LAB/"CU_LEDGER.json");bench=read(LAB/"BENCHMARKS.json");ev=ledger["events"];last=ev[-1]
    total=ev[0]["account"]["balance"]-last["account"]["balance"]
    assert 0<=total<50
    releases={}
    for contract in RAW.glob("swb-research-*/contract.json"):
        record=contract.parent/"released.json"
        rel=read(record) if record.exists() else None
        releases[contract.parent.name]=rel
        if final:
            assert rel is not None and rel["active"]==0 and rel["rate"]==0,(contract.parent.name,rel)
            assert any(x.get("session")==contract.parent.name and x["phase"]=="released" for x in ev),contract.parent
    legacy=tail_summary(RAW/"root-closeout-unittest.log")
    assert (RAW/"root-closeout-compile.log").read_text().strip()=="compileall PASS"
    selfplay=(RAW/"root-closeout-selfplay1000.log").read_text(encoding="utf-8-sig").strip()
    assert "games=1000" in selfplay and "mask_mismatches=0 acceptance=pass" in selfplay
    mixed=(RAW/"root-closeout-mixed-console.log").read_text(encoding="utf-8-sig")
    assert "最终状态" in mixed
    if final:
        assert abs(ledger["total_from_baseline"]-total)<1e-6
        assert last["phase"]=="final_independent_0829",last
        assert last["account"]["active"]==last["account"]["rate"]==last["account"]["local_session_count"]==last["account"]["cli_sessions_status"]==0
        assert abs(bench["actual_cu"]-total)<1e-6 and bench["meter"]["active"]==0
        assert len(legacy)==2,legacy
        assert (LAB/"FINAL_REPORT.md").read_text(encoding="utf-8").splitlines()[2].startswith("最终核查")
    return dict(checked_utc=datetime.now(timezone.utc).isoformat(),phase="final" if final else "preview",documents=documents,
                links=dict(local_references=links,distinct_existing_targets=len(targets),remote_references_listed=urls),
                cleanly_applicable_patch_hashes={k:v["sha256"] for k,v in checks.items()},validated_native_sha256=native_hash,
                worktree_binding_sha256=installed,qualified_current_runtime=latest,matched_current_source_files=len(sources) if latest=="pov91" else None,
                main_checkpoint=dict(path=path.relative_to(LAB).as_posix(),bytes=path.stat().st_size,
                sha256=expected,zip_integrity=True,decisions=10002432),local_suite=research_suite,
                migrated_checkpoint=dict(path=migration["checkpoint"],sha256=migration["checkpoint_sha256"],verified=True),
                legacy_closeout_suite=legacy,selfplay=selfplay,compile=True,mixed_completed=True,
                last_account_event=last,actual_account_cu=total,owned_instance_release_records=releases)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--final",action="store_true");p.add_argument("--worktree",type=Path)
    args=p.parse_args();receipt=inspect(args.final,args.worktree)
    out=RAW/("deliverable-verification.json" if args.final else "deliverable-preview.json")
    tmp=out.with_suffix(".tmp");tmp.write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+"\n",encoding="utf-8");tmp.replace(out)
    print(f"{receipt['phase']} passed, {len(receipt['documents'])} files, {receipt['links']['local_references']} local link occurrences, actual CU {receipt['actual_account_cu']:.6f}")
