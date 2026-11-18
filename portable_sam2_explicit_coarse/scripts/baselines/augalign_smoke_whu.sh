#!/usr/bin/env bash
# =============================================================================
# AUGALIGN-WHU-20261118 G2 smoke 驱动（12 臂逐个短训）
# 判定门（预注册 §6 G2）：
#   (a) 增强实证：管线真实构建 + 抖动实际触发（scale_factor/尺寸分布 dump）
#   (b) 损失有限（无 NaN/Inf）
#   (c) exit 0
# 用法: bash augalign_smoke_whu.sh <arm>   # arm ∈ 见 case 列表
# GPU: 默认 CUDA_VISIBLE_DEVICES=1（可外部覆盖）
# 日志: portable_sam2_explicit_coarse/logs/baselines/augalign_smoke_<arm>_<ts>.log
# =============================================================================
set -u
ARM="${1:?用法: $0 <arm>}"
GPU="${CUDA_VISIBLE_DEVICES:-1}"
TS=$(date +%Y%m%d_%H%M%S)
LOGROOT="/home/wangcheng/project/new/portable_sam2_explicit_coarse/logs/baselines"
LOG="$LOGROOT/augalign_smoke_${ARM}_${TS}.log"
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
    CFG="configs/whu1024/${CFG_NAME}.py"
    cd /home/wangcheng/project/mmdetection
    if [ "$ARM" = m2f ]; then EXTRA="train_cfg.max_iters=60"; else EXTRA="train_cfg.max_epochs=1"; fi
    CUDA_VISIBLE_DEVICES=$GPU $PY_CVT2 tools/train.py "$CFG" \
      --work-dir /tmp/augalign_smoke/$ARM --cfg-options \
      $EXTRA val_interval=9999 val_begin=9999 \
      default_hooks.checkpoint.interval=9999 default_hooks.logger.interval=10 \
      train_dataloader.num_workers=4 > "$LOG" 2>&1
    ;;
  rs4d)
    cd /home/wangcheng/project/RS4D
    # RS4D 为 EpochBasedTrainLoop(800ep)——smoke 用 max_epochs=1（max_iters 会被忽略导致跑满）
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=/home/wangcheng/project/RS4D $PY_CVT2 tools/train.py \
      configs/rs4d/rs4d_bbox-whu-1024_augalign.py \
      --work-dir /tmp/augalign_smoke/rs4d --cfg-options \
      train_cfg.max_epochs=1 val_interval=9999 val_begin=9999 \
      default_hooks.checkpoint.interval=9999 default_hooks.logger.interval=10 \
      train_dataloader.num_workers=4 > "$LOG" 2>&1
    ;;
  catnet)
    # CATNet 为插件仓(无自带 train.py)，原 campaign 入口= site-packages mmdet 的 .mim tools
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=/home/wangcheng/project/CATNet $PY_CVT2 \
      /data2/wangcheng/envs/cvt2/lib/python3.9/site-packages/mmdet/.mim/tools/train.py \
      /home/wangcheng/project/CATNet/configs/whu/cat_mask_rcnn_r50_3x_whu1024_augalign.py \
      --work-dir /tmp/augalign_smoke/catnet --cfg-options \
      train_cfg.max_epochs=1 val_interval=9999 val_begin=9999 \
      default_hooks.checkpoint.interval=9999 default_hooks.logger.interval=10 \
      train_dataloader.num_workers=4 > "$LOG" 2>&1
    ;;
  rsiisn)
    # 【B2 修复】RSIISN 仓无自己的 tools/；原 campaign 真实入口是 site-packages
    # mmdet 的 .mim/tools/train.py（仓内代码经官方补丁替换 site-packages 源码生效）。
    # 绝对路径 config，不依赖 cwd；config 内部 {{fileDirname}} 双层 dirname 自举
    # 已在 cwd=/ 无 PYTHONPATH 下验证注册成功。
    CUDA_VISIBLE_DEVICES=$GPU $PY_MM2 \
      /data2/wangcheng/envs/mm2/lib/python3.9/site-packages/mmdet/.mim/tools/train.py \
      /home/wangcheng/project/RSIISN/configs/whu1024/rsiisn_cascade_swinT_whu1024_augalign.py \
      --work-dir /tmp/augalign_smoke/rsiisn --no-validate --cfg-options \
      runner.max_epochs=1 checkpoint.interval=9999 log_config.interval=10 \
      data.workers_per_gpu=4 > "$LOG" 2>&1
    ;;
  condinst|solov2)
    case "$ARM" in
      condinst) CFG_NAME=condinst_MS_R_50_1x_whu1024_augalign;;
      solov2)   CFG_NAME=solov2_R50_1x_whu1024_augalign;;
    esac
    cd /home/wangcheng/project/AdelaiDet
    CUDA_VISIBLE_DEVICES=$GPU $PY_DT2 tools/train_net.py \
      --num-gpus 1 --config-file "configs/WHU/${CFG_NAME}.yaml" \
      SOLVER.MAX_ITER 50 SOLVER.CHECKPOINT_PERIOD 100000 TEST.EVAL_PERIOD 0 \
      DATALOADER.NUM_WORKERS 4 \
      OUTPUT_DIR /tmp/augalign_smoke/$ARM > "$LOG" 2>&1
    ;;
  maskdino)
    # train_whu.py = campaign 入口(含 whu_train/val/test 注册 + --accum)；G1 复审要求显式 --accum 8
    cd /home/wangcheng/project/MaskDINO
    CUDA_VISIBLE_DEVICES=$GPU $PY_MDINO train_whu.py \
      --config-file configs/whu/maskdino_R50_whu1024_augalign.yaml --accum 8 \
      SOLVER.MAX_ITER 50 SOLVER.CHECKPOINT_PERIOD 100000 TEST.EVAL_PERIOD 0 \
      DATALOADER.NUM_WORKERS 4 \
      OUTPUT_DIR /tmp/augalign_smoke/maskdino > "$LOG" 2>&1
    ;;
  yolo11)
    cd /home/wangcheng/project/new/portable_sam2_explicit_coarse/scripts/baselines
    CUDA_VISIBLE_DEVICES=$GPU $PY_CVT2 run_yolo11s_seg_whu1024_augalign.py \
      --mode smoke --device 0 > "$LOG" 2>&1
    ;;
  *)
    echo "未知 arm: $ARM（可选 maskrcnn/msrcnn/htc/m2f/rtmdet/rs4d/catnet/rsiisn/condinst/solov2/maskdino/yolo11）"; exit 2;;
esac
RC=$?
echo "[smoke] arm=$ARM exit=$RC log=$LOG"
exit $RC
