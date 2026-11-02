#!/bin/bash
#SBATCH -p cpunodes
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH -J download_womd
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
# Download WOMD v1.1 scenario training shards FIRST..LAST (inclusive) into $WOMD_RAW/training.
# Skips shards already present (-n). Usage: sbatch jobs/download_womd.sbatch 200 431
source /w/20262/mnonna/env.sh ml
B=gs://waymo_open_dataset_motion_v_1_1_0/uncompressed/scenario/training
DST=$WOMD_RAW/training
# URLs as arguments: with -m, reading them from stdin (-I) inside a job dropped all but 2.
# gsutil can stall without erroring, so each attempt is time-limited and retried; -n skips
# finished shards and partial downloads resume.
present() { for i in $(seq "$1" "$2"); do printf "$DST/training.tfrecord-%05d-of-01000\n" "$i"; done | xargs ls 2>/dev/null | wc -l; }
for attempt in 1 2 3 4 5 6; do
  missing=$(for i in $(seq "$1" "$2"); do f=$(printf "training.tfrecord-%05d-of-01000" "$i"); [ -f "$DST/$f" ] || echo "$B/$f"; done)
  [ -z "$missing" ] && break
  echo "attempt $attempt: $(echo $missing | wc -w) shards missing"
  timeout 1800 gsutil -m -o "GSUtil:parallel_process_count=8" cp -n $missing "$DST/" 2>&1 \
    | grep -vE "^Copying|files\]|^\s*$" | grep -v "crcmod\|sliced object\|significantly faster\|NOTE: You are"
done
n=$(present "$1" "$2")
echo "shards $1-$2 present: $n of $(( $2 - $1 + 1 )); training dir: $(ls $DST | wc -l) files, $(du -sh $DST/ | cut -f1)"
[ "$n" -eq $(( $2 - $1 + 1 )) ]
