#!/usr/bin/env bash
# =============================================================================
# AUGALIGN WHU test 助手: 对齐臂 best ckpt → test 2220 终评
# 用法: CUDA_VISIBLE_DEVICES=<n> bash augalign_test_whu.sh <arm>
# torch2.6 weights_only 逃逸已内置(断点自产)
# =============================================================================
set -u
ARM="${1:?用法: $0 <arm>}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
PY=/data2/wangcheng/envs/cvt2/bin/python
WD=/data1/wangcheng/checkpoint/whu1024_baselines/augalign

case "$ARM" in
  maskrcnn) CFG=mask-rcnn_r50_fpn_1x_whu1024_augalign; D=maskrcnn/mask-rcnn_r50_fpn_1x_whu1024_bs8ai2_augalign; SEL=best_coco_segm_mAP_epoch_12.pth;;
  msrcnn)   CFG=ms-rcnn_r50-caffe_fpn_1x_whu1024_augalign; D=msrcnn/ms-rcnn_r50-caffe_fpn_1x_whu1024_bs4ai4_augalign; SEL=best_coco_segm_mAP_epoch_11.pth;;
  htc)      CFG=htc-without-semantic_r50_fpn_1x_whu1024_augalign; D=htc/htc-without-semantic_r50_fpn_1x_whu1024_bs4ai4_augalign; SEL=latest;;
  *) echo "按需扩展(自动探测 best)";;
esac
# 自动探测 best(未硬编码时)
if [ "$SEL" = latest ]; then
  SEL=$(ls -t $WD/$D/best_*.pth 2>/dev/null | head -1 || ls -t $WD/$D/latest.pth)
  SEL=${SEL##*/}
fi
cd /home/wangcheng/project/mmdetection
LOG=/home/wangcheng/project/new/portable_sam2_explicit_coarse/logs/baselines/augalign_test_${ARM}_$(date +%Y%m%d_%H%M%S).log
CUDA_VISIBLE_DEVICES=$GPU $PY tools/test.py "configs/whu1024/${CFG}.py" "$WD/$D/$SEL" --work-dir "$WD/$D/test_out" > "$LOG" 2>&1
RC=$?
echo "[test] arm=$ARM ckpt=$SEL exit=$RC log=$LOG"
grep -E "coco/bbox_mAP:|coco/segm_mAP:" "$LOG" | tail -1
exit $RC
