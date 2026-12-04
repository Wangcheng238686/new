#!/usr/bin/env bash
# =============================================================================
# AUGALIGN-WHU-20261118 G3 全量发射驱动（v2.0 契约，原调度原样，无任何覆盖）
# 用法: CUDA_VISIBLE_DEVICES=<n> bash augalign_full_whu.sh <arm>
# 日志: logs/baselines/augalign_full_<arm>_<ts>.log
# EXP-ID 映射见 docs/EXP_REGISTRY.md AUGALIGN 家族行（EXP-0054..0065）
# =============================================================================
set -u
ARM="${1:?用法: $0 <arm> [resume]}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
# resume 旗标: mmengine/d2 系透传 --resume; mmdet2 系换 --resume-from latest.pth
RES="${2:-}"
# torch2.6 weights_only 新默认拒载 mmengine/d2 断点(非张量元数据);断点自产可信,仅 resume 生效
[ "$RES" = resume ] && export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
TS=$(date +%Y%m%d_%H%M%S)
LOGROOT="/home/wangcheng/project/new/portable_sam2_explicit_coarse/logs/baselines"
LOG="$LOGROOT/augalign_full_${ARM}_${TS}.log"
PY_CVT2=/data2/wangcheng/envs/cvt2/bin/python
PY_MM2=/data2/wangcheng/envs/mm2/bin/python
PY_DT2=/data2/wangcheng/envs/dt2/bin/python
PY_MDINO=/data2/wangcheng/envs/mdino/bin/python

case "$ARM" in
  maskrcnn|msrcnn|htc|m2f|rtmdet)
    case "$ARM" in
      maskrcnn) CFG_NAME=mask-rcnn_r50_fpn_1x_whu1024_augalign;;
      msrcnn)   CFG_NAME=ms-rcnn_r50-caffe_fpn_1x_whu1024_augalign;;
      htc)      CFG_NAME=htc-without-semantic_r50_fpn_1x_whu1024_augalign;;
      m2f)      CFG_NAME=mask2former_r50_whu1024_augalign;;
      rtmdet)   CFG_NAME=rtmdet-ins_s_300e_whu1024_augalign;;
    esac
    cd /home/wangcheng/project/mmdetection
    RS_FLAG=""; [ "$RES" = resume ] && RS_FLAG="--resume"
    CUDA_VISIBLE_DEVICES=$GPU $PY_CVT2 tools/train.py "configs/whu1024/${CFG_NAME}.py" $RS_FLAG > "$LOG" 2>&1
    ;;
  rs4d)
    cd /home/wangcheng/project/RS4D
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=/home/wangcheng/project/RS4D $PY_CVT2 tools/train.py \
      configs/rs4d/rs4d_bbox-whu-1024_augalign.py $([ "$RES" = resume ] && echo --resume) > "$LOG" 2>&1
    ;;
  catnet)
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=/home/wangcheng/project/CATNet $PY_CVT2 \
      /data2/wangcheng/envs/cvt2/lib/python3.9/site-packages/mmdet/.mim/tools/train.py \
      /home/wangcheng/project/CATNet/configs/whu/cat_mask_rcnn_r50_3x_whu1024_augalign.py $([ "$RES" = resume ] && echo --resume) > "$LOG" 2>&1
    ;;
  rsiisn)
    CUDA_VISIBLE_DEVICES=$GPU $PY_MM2 \
      /data2/wangcheng/envs/mm2/lib/python3.9/site-packages/mmdet/.mim/tools/train.py \
      /home/wangcheng/project/RSIISN/configs/whu1024/rsiisn_cascade_swinT_whu1024_augalign.py $([ "$RES" = resume ] && echo --resume-from /data1/wangcheng/checkpoint/whu1024_baselines/augalign/rsiisn/rsiisn_cascade_swinT_whu1024_bs2ai4_12ep_augalign/latest.pth) > "$LOG" 2>&1
    ;;
  condinst|solov2)
    case "$ARM" in
      condinst) CFG_NAME=condinst_MS_R_50_1x_whu1024_augalign;;
      solov2)   CFG_NAME=solov2_R50_1x_whu1024_augalign;;
    esac
    cd /home/wangcheng/project/AdelaiDet
    CUDA_VISIBLE_DEVICES=$GPU $PY_DT2 tools/train_net.py \
      --num-gpus 1 --config-file "configs/WHU/${CFG_NAME}.yaml" $([ "$RES" = resume ] && echo --resume) > "$LOG" 2>&1
    ;;
  maskdino)
    cd /home/wangcheng/project/MaskDINO
    CUDA_VISIBLE_DEVICES=$GPU $PY_MDINO train_whu.py \
      --config-file configs/whu/maskdino_R50_whu1024_augalign.yaml --accum 8 $([ "$RES" = resume ] && echo --resume) > "$LOG" 2>&1
    ;;
  yolo11)
    cd /home/wangcheng/project/new/portable_sam2_explicit_coarse/scripts/baselines
    CUDA_VISIBLE_DEVICES=$GPU $PY_CVT2 run_yolo11s_seg_whu1024_augalign.py \
      --mode train --device 0 $([ "$RES" = resume ] && echo --resume) > "$LOG" 2>&1
    ;;
  *)
    echo "未知 arm: $ARM"; exit 2;;
esac
RC=$?
echo "[full] arm=$ARM exit=$RC log=$LOG"
exit $RC
