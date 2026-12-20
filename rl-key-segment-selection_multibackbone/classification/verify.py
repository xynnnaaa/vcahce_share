import sys,json,hashlib
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa
def digest(rows):
 h=hashlib.sha256()
 for row in rows:
  h.update((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode())
 return h.hexdigest()
def fingerprint(p):
 return digest(pq.read_table(p,columns=['dataset_name','id','prompt','response_llama_3_8b','ID_Set']).to_pylist())
def segments(p):
 return digest([json.loads(line)['segments'] for line in open(p)])
if __name__=='__main__':
 d=Path(sys.argv[1])
 ref=json.loads(Path(__file__).with_name('fingerprints.json').read_text())
 for name,sha in ref.items():
  if name.endswith('.jsonl') != (sys.argv[2]=='segments'):continue
  actual=(segments if name.endswith('.jsonl') else fingerprint)(d/name)
  print(name,actual)
  if actual!=sha:raise SystemExit('Mismatch: '+name)
 if sys.argv[2]=='split':
  t=pq.read_table(d/'test.parquet',columns=['prompt','ID_Set'])
  pq.write_table(t,d/'test_idset_only.parquet',compression='zstd')
