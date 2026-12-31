#!/usr/bin/env bash
set -euo pipefail
cd /home/sl/iris-v2
B=$PWD/runs/v6-tune-20261227
export PYTHONPATH="$B/hf-runtime:$B/runtime"
L=(runs/launch_1c_v6_plan?_34l.sh)
test "${#L[@]}" -eq 1
while IFS='=' read -r k v; do
  case "$k" in PY|LMEVAL|DATA|TOK|TOK_DIR|WIKI|SLIM|LAMBADA) printf -v "$k" '%s' "$v";; esac
done < "${L[0]}"
mode=$1
name=$2
[[ "$name" =~ ^[a-z][a-z0-9_]+$ ]]
OUT=$B/$name
st=$3
lr=${4:-0.002}
wu=${5:-25}
low=${6:-0.03}
wd=${7:-0.1}
hidden=${8:-2}
case "$st" in
  220) depth=12; save=110; keep=2;;
  954) depth=34; save=200; keep=3;;
  3815) depth=34; save=250; keep=4; DATA=$B/data-1b;;
  11444) depth=34; save=500; keep=4; DATA=$B/data-3b;;
  4) depth=34; save=2; keep=2;;
  *) exit 2;;
esac
case "$mode" in train|run|eval|lm|probe|resume) ;; *) exit 2;; esac
if [[ "$mode" =~ ^(run|train|resume)$ ]]; then
  test ! -e "$OUT"
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  if [[ $st -gt 954 ]]; then
    test -s "$DATA/verified.json"
  fi
  more=()
  if [[ $mode = resume ]]; then more+=(--resume "$B/$9"); fi
  "$PY" -u train.py --data "$DATA" --output "$OUT" --steps "$st" --warmup-steps "$wu" \
      --peak-lr "$lr" --min-lr-ratio "$low" --weight-decay "$wd" --hidden-lr-multiplier "$hidden" \
      --effective-batch 256 --microbatch 32 --seq-len 1024 --seed 2027 --save-every "$save" --keep-checkpoints "$keep" --workers 2 \
      --n-layer "$depth" --hidden-size 512 --num-heads 8 --expansion 1 --num-slots 64 --intermediate-size 1344 \
      --ffn-taper-ratio 0.6 --retention-prior-mode head_stratified --slot-erase --readout-mode read_before_write \
      --gate-granularity head --state-norm-eps 0.25 --decay-lora-rank 64 --out-gate-rank 96 --value-gate-rank 64 \
      --bandsplit-conv --kernel-slot-bias --h47-sparse-coupled-erase --short-dc-scan --state-aware-out-gate \
      --use-decoupled-residual-stream --residual-x-init 0.965 --use-content-aware-write-erase "${more[@]}"
  if [[ $mode = train || $st = 4 ]]; then exit 0; fi
fi
ck=$OUT/checkpoint-$st
test -s "$OUT/result.json"
test -s "$ck/pytorch_model.bin"
if [[ $mode != lm ]]; then
  if [[ $mode != probe ]]; then
    "$PY" -u evaluate.py --checkpoint "$ck" --wiki-samples "$WIKI" --tokenizer "$TOK" --output "$OUT/wikitext-eval.json" --batch-size 4
    "$PY" -u evaluate.py --checkpoint "$ck" --slim "$SLIM" --output "$OUT/slim-eval.json" --batch-size 4
    "$PY" -u evaluate.py --checkpoint "$ck" --lambada "$LAMBADA" --tokenizer "$TOK" --output "$OUT/lambada-eval.json" --batch-size 32
  fi
  "$PY" -u runs/v6_deep_mri.py --name "$name" --ckpt "$ck" --tok "$TOK" --wiki "$WIKI" --slim "$SLIM" \
     --out-json "$OUT/deep-mri.json" --out-npz "$OUT/deep-mri.npz"
  if [[ $mode = probe ]]; then exit 0; fi
fi
HF_EXP=$B/official_v6_$name
"$PY" -u runs/export_hf_for_lmeval.py --out "$HF_EXP" --ckpt "$ck" --tok-dir "$TOK_DIR" --kind iris --repo-root "$PWD"
export HF_ENDPOINT=https://hf-mirror.com
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
"$LMEVAL" --model hf --model_args "pretrained=$HF_EXP,trust_remote_code=True,dtype=bfloat16" \
 --tasks hellaswag,arc_easy,arc_challenge,piqa --num_fewshot 0 --batch_size 32 --output_path "$OUT/lmeval_bf16"
"$PY" - "$OUT/lmeval_bf16" <<'CHECK'
import json,sys,pathlib
results=list(pathlib.Path(sys.argv[1]).rglob('results_*.json'))
assert len(results)==1 and json.load(results[0].open())['config']['model_dtype']=='torch.bfloat16'
CHECK
echo "EVALUATED $name"
