#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
case "$1" in
download)
cd "$data"
hash=2dd9eea5aec365ac614e43961e1a6341c88685eb3f1acf362f21c1998985707a
url='https://hf-mirror.com/datasets/vCache/SemBenchmarkClassification/resolve/main/train.parquet?download=true'
if [[ ! -e train.parquet ]]; then
  for attempt in 1 2 3 4 5; do
    if curl --silent --show-error --fail --location --connect-timeout 25 --speed-time 90 --speed-limit 1024 -C - -o train.parquet.part "$url"; then
      break
    fi
    [[ "$attempt" -lt 5 ]] || exit 1
    sleep 10
  done
  printf '%s  %s\n' "$hash" train.parquet.part | sha256sum -c -
  mv -n train.parquet.part train.parquet
fi

printf '%s  %s\n' "$hash" train.parquet | sha256sum -c -
;;
split)
test ! -e "$split/train.parquet" || { echo 'Split already exists. Use verify.'; exit 1; }
mkdir -p "$split"
cp "$kit/split_dataset.py" "$split/"
"$py" "$split/split_dataset.py"
"$py" "$kit/verify.py" "$split" split
;;
verify) "$py" "$kit/verify.py" "$split" split ;;
segment)
mkdir -p "$shared"
cp "$kit/prepare_training.py" "$shared/"
"$py" "$shared/prepare_training.py" segment
"$py" "$kit/verify.py" "$shared" segments
;;
reference|mine)
"$py" "$kit/verify.py" "$shared" segments
if [[ $1 == mine ]]; then "$py" "$shared/prepare_training.py" mine "$embed"; fi
"$py" "$kit/pairs.py" "$shared" "$1"
;;
*) exit 2;;
esac
