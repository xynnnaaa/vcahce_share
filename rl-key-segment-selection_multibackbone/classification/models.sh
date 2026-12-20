#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
# Never download into the read-only model fallback.
if [[ -z "${BGE:-}" ]]; then embed=/data1/zhengzishan/models/bge-base-en-v1.5; fi
for dest in "$embed" "$bart"; do
  case "$(realpath -m "$dest")" in /data2|/data2/*) echo "Read-only model path: $dest" >&2; exit 1;; esac
done
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
"$py" - "$embed" "$bart" <<'PY'
import sys
from huggingface_hub import snapshot_download
for repo,dest,files in [
 ('BAAI/bge-base-en-v1.5',sys.argv[1],['*.json','*.txt','model.safetensors','1_Pooling/*']),
 ('sshleifer/distilbart-cnn-12-6',sys.argv[2],['config.json','merges.txt','pytorch_model.bin','tokenizer_config.json','vocab.json'])]:
 snapshot_download(repo_id=repo,local_dir=dest,allow_patterns=files,max_workers=2)
PY
