"""Identify actual cost and timed modifiers before constructing horizon-sensitive positions."""
import json
from pathlib import Path
from rule_audit import walk

ROOT=Path(__file__).resolve().parent
core=ROOT/"raw/v62-runtime";b=json.loads((core/"data/bundle.json").read_bytes())
cards={r["card_id"]:r for r in b["cards"]};closure={r["id"]:r for r in json.loads((ROOT/"raw/rule-audit.json").read_bytes())["cards"]}
rows=[]
for section,value in b.items():
    if section=="cards" or not isinstance(value,list):continue
    for item in value:
        if isinstance(item,dict):cid=item.get("card_id");body=item
        elif isinstance(item,list) and len(item)==2:
            key,body=item
            cid=key if isinstance(key,int) else (body.get("source_card_id") if isinstance(body,dict) else None)
        else:continue
        if cid not in cards:continue
        for op in walk(body):
            kind=op.get("kind","");d=op.get("duration")
            if not isinstance(kind,str) or not d:continue
            if "cost" in kind or (op.get("mode") in ("set","subtract","halve_round_up","add") and kind in ("add_card","draw","return_to_hand")) or (d!="permanent" and kind in ("buff_unit","grant_keyword","modify_attack_capacity","grant_attack_restriction","grant_targeting_restriction")):
                rows.append(dict(card=cid,name=cards[cid]["name"],class_id=cards[cid]["class_id"],section=section,
                                 initial=closure.get(cid,{}).get("initial",False),in_closure=cid in closure,kind=kind,duration=d,
                                 mode=op.get("mode"),amount=op.get("amount"),secondary=op.get("secondary_amount"),target=op.get("target"),
                                 expression=op.get("amount_expr"),keyword=op.get("keyword")))
(ROOT/"raw/modifier-inventory.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")
