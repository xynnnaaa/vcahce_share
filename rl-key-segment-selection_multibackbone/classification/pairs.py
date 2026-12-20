import json,sys,shutil
from pathlib import Path
d=Path(sys.argv[1])
ref=Path(__file__).parent
if sys.argv[2]=='reference':
 shutil.copyfile(ref/'reference_pools.json',d/'train_hard_negative_pools.json')
 val={r['pair_index']:r for r in map(json.loads,open(d/'validation_segments.jsonl'))}
 with open(d/'validation_pairs.jsonl','w') as out:
  for a,b,y,kind in json.loads((ref/'reference_pairs.json').read_text()):
   pair=dict(correct=y,negative_sampling=kind)
   for side,key in [('a',a),('b',b)]:
    for field in ['segments','prompt','ID_Set','pair_index']:
     pair[('id' if field=='ID_Set' else field)+'_'+side]=val[key][field]
   assert (val[a]['ID_Set']==val[b]['ID_Set'])==bool(y)
   print(json.dumps(pair,ensure_ascii=False),file=out)
a=list(map(json.loads,open(d/'validation_pairs.jsonl')))
assert len(a)==400 and sum(r['correct'] for r in a)==200
assert all(str(r['pair_index_'+side]).startswith('val_') for r in a for side in 'ab')
assert len(json.load(open(d/'train_hard_negative_pools.json')))==10000
shutil.copyfile(d/'validation_pairs.jsonl',d/'validation_pairs_unique.jsonl')
