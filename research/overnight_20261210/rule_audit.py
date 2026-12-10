"""Inventory reachable card references and derive rule-observation queries from the compiled bundle."""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def walk(value):
    if isinstance(value, list):
        for item in value:
            yield from walk(item)
    elif isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk(child)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("core", type=Path)
    parser.add_argument("--write-registry", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).parent
    bundle_path = args.core / "data/bundle.json"
    bundle = json.loads(bundle_path.read_bytes())
    decks = json.loads((args.core / "data/decks/fixtures.json").read_bytes())
    cards = {c["card_id"]: c for c in bundle["cards"]}
    initial = {c for d in decks for c in d["card_ids"]}
    rules = collections.defaultdict(list)
    for section, rows in bundle.items():
        if section == "cards" or not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, dict):
                owner, payload = row.get("card_id"), row
            elif isinstance(row, list) and len(row)==2:
                key, payload = row
                owner = key if isinstance(key,int) else (payload.get("source_card_id") if isinstance(payload,dict) else None)
            else:
                continue
            if owner in cards:
                rules[owner].append((section,payload))
    # Named effects can also be granted by a card other than their original source.
    named = {key: payload for section in ("emblem_defs","faith_defs") for key,payload in bundle[section]}
    referenced_effects = collections.defaultdict(set)
    for cid, rows in list(rules.items()):
        for _section,payload in list(rows):
            for node in walk(payload):
                for key in ("emblem_id","faith_id"):
                    name=node.get(key)
                    if name in named: referenced_effects[cid].add(name)
        for name in sorted(referenced_effects[cid]):
            rows.append(("named_leader_effect",named[name]))
    closure = set(initial)
    queue = list(initial)
    while queue:
        cid = queue.pop()
        for _, rule in rules[cid]:
            for node in walk(rule):
                refs = [node.get("card_id"), node.get("source_card_id"), *(node.get("card_ids") or [])]
                for ref in refs:
                    if isinstance(ref, int) and ref in cards and ref not in closure:
                        closure.add(ref)
                        queue.append(ref)
    queries = {}
    dependencies = {}
    for cid, rows in list(rules.items()):
        reads = set()
        for _, rule in rows:
            for node in walk(rule):
                typ = node.get("type", "")
                if not isinstance(typ, str):
                    continue
                if any(k in typ for k in ("entered", "destroyed", "played", "this_turn", "this_match", "fusion", "graveyard", "evolved", "cooperation", "shadows", "history")):
                    reads.add(typ)
                if typ.startswith("controller_entered_follower_"):
                    query = {"distinct_names": "distinct" in typ, "filter": {k:v for k,v in (node.get("card_filter") or {}).items() if v is not None and v != []}}
                    queries[json.dumps(query, sort_keys=True, ensure_ascii=False)] = query
        if cid in closure:
            dependencies[cid] = sorted(reads)
    # Published query columns remain stable when a deeper rule traversal discovers additional queries.
    catalog = args.core / "data/observation_queries.json"
    existing = json.loads(catalog.read_bytes()) if catalog.exists() else []
    keys = [json.dumps(q,sort_keys=True,ensure_ascii=False) for q in existing]
    registry = existing + [queries[k] for k in sorted(queries) if k not in keys]
    rows = []
    for i in sorted(closure):
        nodes = [node for _,payload in rules[i] for node in walk(payload)]
        ops = sorted({n["kind"] for n in nodes if isinstance(n.get("kind"),str)})
        amount = sorted({n["amount_source"] for n in nodes if isinstance(n.get("amount_source"),str)})
        listeners = sorted({n["event"] for n in nodes if isinstance(n.get("event"),str)})
        rows.append({"id":i, "name":cards[i]["name"], "initial":i in initial, "sections":sorted({s for s,_ in rules[i]}),
                     "rule_history_reads":dependencies.get(i,[]),"operations_or_passives":ops,"amount_sources":amount,
                     "listener_events":listeners,"named_effects":sorted(referenced_effects[i])})
    report = {"bundle_sha256":hashlib.sha256(bundle_path.read_bytes()).hexdigest(), "fixture_names":[d["name"] for d in decks], "initial_count":len(initial), "explicit_reference_closure_count":len(closure), "caveat":"The closure covers literal rule card_id/card_ids references, not every possible generated, stolen, transformed or dynamically selected card.", "entry_queries":registry, "cards":rows}
    (root/"raw/rule-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),encoding="utf8")
    if args.write_registry:
        (args.core/"data/observation_queries.json").write_text(json.dumps(registry, ensure_ascii=False, indent=2)+"\n",encoding="utf8")
    print(len(initial),len(closure),registry)


if __name__ == "__main__":
    main()
