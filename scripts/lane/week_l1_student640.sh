#!/usr/bin/env bash
# Week plan L1 (phone_lane_ufld_student_protocol_v1 amendment "L1 640x256"): lane student at input 640x256, the deployed recipe
# (distillation weight 0.25 to the CLRNet teacher clrnet-r18.onnx a6f17c53, 30 epochs, save every 5), one seed per call.
# Steps: train -> predict + score VAL full/curve for every saved epoch -> keep best + last checkpoint only (disk) ->
# export best to ONNX -> QNN QDQ u16 per-channel -> VAL F1 of the QDQ file through ORT CPU with LaneCleaner v3.
# VAL only; CULane test never read. Writes $B/results/w640_seed<seed>_summary.json (read by the gate) and prints DONE.
#   bash scripts/lane/week_l1_student640.sh 17
set -eo pipefail
S=${1:?seed}
export UFLD_INPUT_WH=640x256
WT=/mnt/e/wt_week_lane; C="/mnt/e/Đồ án/data/canonical/CULane"; B=/mnt/d/FA26AI71_lane_student
R=$B/w640_seed$S; P=$B/pred_w640; RES=$B/results; TD=$B/teacher_train; X=$B/export_w640_seed$S
CURVE=/mnt/d/FA26AI71_lane_curve/c0/val_curve.txt
mkdir -p $R $P $RES $X
[[ -f $TD/DONE ]] || { echo "teacher predictions missing: $TD"; exit 2; }
source ~/miniforge3/etc/profile.d/conda.sh && conda activate adas-lane-baselines
cd $WT
if [[ ! -f $R/ep30.pth ]]; then
  echo "$(date -Is) TRAIN w640 seed $S"
  python scripts/lane/train_ufldv2_student.py --culane "$C" --out $R --seed $S --epochs 30 --workers ${STUDENT_WORKERS:-4} \
    --teacher-dir $TD/predictions --distill 0.25
fi
for ck in $R/ep*.pth; do
  e=$(basename $ck .pth); out=$RES/w640_seed${S}_$e.json; pd=$P/seed${S}_$e
  [[ -f $out ]] && continue
  python scripts/lane/train_ufldv2_student.py --predict $ck --culane "$C" --list list/val.txt --pred-out $pd --workers ${STUDENT_WORKERS:-4}
  CULANE_ROOT="$C" python scripts/lane/eval_subset.py --pred $pd --lists "full=$C/list/val.txt" curve=$CURVE --out $out \
    | python -c "import json,sys;d=json.load(sys.stdin);print('w640 s$S $e', round(d['full']['f1'],4), round(d['curve']['f1'],4))"
done
# best saved epoch by VAL full F1 (ties -> earlier epoch); keep best + ep30, remove the other checkpoints and prediction dirs
BEST=$(python - $RES $S <<'PY'
import json, sys, glob, re
res, s = sys.argv[1], sys.argv[2]
rows = sorted((json.load(open(f))["full"]["f1"], -int(re.search(r"_ep(\d+)\.json$", f).group(1)), f)
              for f in glob.glob(f"{res}/w640_seed{s}_ep*.json"))
print("ep%02d" % -rows[-1][1])
PY
)
echo "best $BEST"
for ck in $R/ep*.pth; do e=$(basename $ck .pth); [[ $e == "$BEST" || $e == ep30 ]] || rm -f "$ck"; done
for d in $P/seed${S}_ep*; do e=${d##*_}; [[ $e == "$BEST" ]] || rm -rf "$d"; done
# ONNX (fp32, NCHW 1x3x256x640) of the best epoch
if [[ ! -f $X/ufldv2s640_student.onnx ]]; then
  python - $R/$BEST.pth $X/ufldv2s640_student.onnx <<'PY'
import sys, torch
sys.path.insert(0, "scripts/lane")
from ufldv2_student import IMG_H, IMG_W, UfldV2Student
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
assert tuple(ck["input_wh"]) == (IMG_W, IMG_H)
m = UfldV2Student(grid=ck["grid"], hidden=ck["hidden"]).eval(); m.load_state_dict(ck["model"])
x = torch.rand(1, 3, IMG_H, IMG_W)
torch.onnx.export(m, x, sys.argv[2], input_names=["images"], output_names=["logits"], opset_version=17, dynamo=False)
print("onnx", sys.argv[2], IMG_W, IMG_H)
PY
fi
conda deactivate
EV=~/e5_export_venv/bin/python
# QNN QDQ u16 activations, per-channel weights (calibration on 300 train images; script copied from app/exp-test-20261110 @746d1bd)
QDQ=$(ls $X/qdq/ufldv2s640_student_qdq_u16_pc.onnx 2>/dev/null | head -1 || true)
if [[ -z "$QDQ" ]]; then
  $EV scripts/phone/export_student_qdq.py --onnx $X/ufldv2s640_student.onnx --culane "$C" --ref-dir $WT/scripts/lane --out $X/qdq --act u16 --per-channel --name ufldv2s640_student
  QDQ=$(ls $X/qdq/ufldv2s640_student_qdq_u16_pc.onnx | head -1)
fi
[[ -f $X/qdq_val_clean/val_f1.json ]] || \
  $EV scripts/phone/eval_student_onnx_val.py --onnx "$QDQ" --ref-dir $WT/scripts/lane --culane "$C" --out $X/qdq_val_clean --clean
python3 - $RES $S $BEST $X "$QDQ" <<'PY'
import glob, hashlib, json, os, sys
res, s, best, x, qdq = sys.argv[1:6]
d = json.load(open(f"{res}/w640_seed{s}_{best}.json"))
qv = json.load(open(os.path.join(x, "qdq_val_clean", "val_f1.json")))["eval"]
q = {"full_f1": qv["full"]["f1"], "curve_f1": qv.get("curve", {}).get("f1"), "lane_clean": "v3", "runtime": "ORT CPU (QDQ params as HTP)"}
summ = {"run": f"w640_seed{s}", "input_wh": [640, 256], "distill": 0.25, "best_epoch": best,
        "val_full_f1": d["full"]["f1"], "val_curve_f1": d["curve"]["f1"], "gate": "VAL full F1 >= 0.755368",
        "pass": d["full"]["f1"] >= 0.755368, "onnx": os.path.join(x, "ufldv2s640_student.onnx"),
        "qdq": qdq, "qdq_sha256": hashlib.sha256(open(qdq, "rb").read()).hexdigest(), "qdq_val_clean": q, "test_used": False}
json.dump(summ, open(f"{res}/w640_seed{s}_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
PY
echo "DONE w640 seed $S"
