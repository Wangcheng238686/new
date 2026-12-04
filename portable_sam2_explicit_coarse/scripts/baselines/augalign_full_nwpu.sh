#!/usr/bin/env bash
# =============================================================================
# AUGALIGN NWPU 发射驱动（smoke/full 二合一，v2.1 契约）
# 用法: CUDA_VISIBLE_DEVICES=<n> bash augalign_full_nwpu.sh <arm> [smoke|full|resume]
#   smoke: 短训(1ep/60-50iter, val 关)  full: 原调度  resume: 断点续跑
# 日志: logs/baselines/augalign[ _smoke|_full]_nwpu_<arm>_<ts>.log
# 环境锚定(审核S1): adet 两臂 PYTHONPATH=/data2/wangcheng/detectron2-v0.6
# =============================================================================
set -u
ARM="${1:?用法: $0 <arm> [smoke|full|resume]}"
MODE="${2:-full}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
TS=$(date +%Y%m%d_%H%M%S)
LOGROOT="/home/wangcheng/project/new/portable_sam2_explicit_coarse/logs/baselines"
TAG=$([ "$MODE" = smoke ] && echo smoke || echo full)
LOG="$LOGROOT/augalign_${TAG}_nwpu_${ARM}_${TS}.log"
PY_CVT2=/data2/wangcheng/envs/cvt2/bin/python
PY_MM2=/data2/wangcheng/envs/mm2/bin/python
PY_DT2=/data2/wangcheng/envs/dt2/bin/python
PY_MDINO=/data2/wangcheng/envs/mdino/bin/python

# smoke 覆盖集（各臂用 mmengine/d2 原生旗标）
SM_MME="train_cfg.max_epochs=1 val_interval=9999 val_begin=9999 default_hooks.checkpoint.interval=9999 default_hooks.logger.interval=10 train_dataloader.num_workers=4"
SM_ITER_ARMS="m2f rs4d"
RS=""; [ "$MODE" = resume ] && RS="--resume"
# torch2.6 weights_only 新默认拒载断点元数据;断点自产可信,仅 resume 生效
[ "$MODE" = resume ] && export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

case "$ARM" in
  maskrcnn|msrcnn|htc|m2f|rtmdet)
    case "$ARM" in
      maskrcnn) CFG=mask-rcnn_r50_fpn_1x_nwpu_augalign;;
      msrcnn)   CFG=ms-rcnn_r50-caffe_fpn_1x_nwpu_augalign;;
      htc)      CFG=htc-without-semantic_r50_fpn_1x_nwpu_augalign;;
      m2f)      CFG=mask2former_r50_nwpu_augalign;;
      rtmdet)   CFG=rtmdet-ins_s_300e_nwpu_augalign;;
    esac
    cd /home/wangcheng/project/mmdetection
    EXTRA=""
    if [ "$MODE" = smoke ]; then
      case " $SM_ITER_ARMS " in *" $ARM "*) EXTRA="train_cfg.max_iters=60 val_interval=9999 val_begin=9999 default_hooks.checkpoint.interval=9999 default_hooks.logger.interval=10 train_dataloader.num_workers=4";; *) EXTRA="$SM_MME";; esac
    fi
    CUDA_VISIBLE_DEVICES=$GPU $PY_CVT2 tools/train.py "configs/nwpu/${CFG}.py" $RS $([ -n "$EXTRA" ] && echo --cfg-options $EXTRA) > "$LOG" 2>&1
    ;;
  rs4d)
    cd /home/wangcheng/project/RS4D
    EXTRA=""; [ "$MODE" = smoke ] && EXTRA="--cfg-options train_cfg.max_epochs=1 val_interval=9999 val_begin=9999 default_hooks.checkpoint.interval=9999 default_hooks.logger.interval=10 train_dataloader.num_workers=4"
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=/home/wangcheng/project/RS4D $PY_CVT2 tools/train.py \
      configs/rs4d/rs4d_bbox-nwpu-1024_augalign.py $RS $EXTRA > "$LOG" 2>&1
    ;;
  catnet)
    EXTRA=""; [ "$MODE" = smoke ] && EXTRA="--cfg-options train_cfg.max_epochs=1 val_interval=9999 val_begin=9999 default_hooks.checkpoint.interval=9999 default_hooks.logger.interval=10 train_dataloader.num_workers=4"
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=/home/wangcheng/project/CATNet $PY_CVT2 \
      /data2/wangcheng/envs/cvt2/lib/python3.9/site-packages/mmdet/.mim/tools/train.py \
      /home/wangcheng/project/CATNet/configs/nwpu/cat_mask_rcnn_r50_3x_nwpu_augalign.py $RS $EXTRA > "$LOG" 2>&1
    ;;
  rsiisn)
    RS2=""; if [ "$MODE" = resume ]; then RS2="--resume-from /data1/wangcheng/checkpoint/nwpu_vhr10_baselines/augalign/rsiisn/rsiisn_cascade_swinT_nwpu_bs2ai4_12ep_augalign/latest.pth"; fi
    EXTRA=""; [ "$MODE" = smoke ] && EXTRA="--cfg-options runner.max_epochs=1 checkpoint.interval=9999 log_config.interval=10 data.workers_per_gpu=4"
    CUDA_VISIBLE_DEVICES=$GPU $PY_MM2 \
      /data2/wangcheng/envs/mm2/lib/python3.9/site-packages/mmdet/.mim/tools/train.py \
      /home/wangcheng/project/RSIISN/configs/nwpu/rsiisn_cascade_swinT_nwpu_augalign.py $RS2 $EXTRA > "$LOG" 2>&1
    ;;
  condinst|solov2)
    case "$ARM" in
      condinst) CFG=condinst_MS_R_50_1x_nwpu_augalign;;
      solov2)   CFG=solov2_R50_1x_nwpu_augalign;;
    esac
    cd /home/wangcheng/project/AdelaiDet
    EXTRA=""; [ "$MODE" = smoke ] && EXTRA="SOLVER.MAX_ITER 50 SOLVER.CHECKPOINT_PERIOD 100000 TEST.EVAL_PERIOD 0 DATALOADER.NUM_WORKERS 4 OUTPUT_DIR /tmp/augalign_smoke_nwpu/$ARM"
    # 审核S1锚定: d2 0.6
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=/data2/wangcheng/detectron2-v0.6 $PY_DT2 tools/train_net.py \
      --num-gpus 1 --config-file "configs/NWPU/${CFG}.yaml" $RS $EXTRA > "$LOG" 2>&1
    ;;
  maskdino)
    cd /home/wangcheng/project/MaskDINO
    EXTRA=""; [ "$MODE" = smoke ] && EXTRA="SOLVER.MAX_ITER 50 SOLVER.CHECKPOINT_PERIOD 100000 TEST.EVAL_PERIOD 0 DATALOADER.NUM_WORKERS 4 OUTPUT_DIR /tmp/augalign_smoke_nwpu/maskdino"
    CUDA_VISIBLE_DEVICES=$GPU $PY_MDINO train_nwpu.py \
      --config-file configs/nwpu/maskdino_R50_nwpu_augalign.yaml --accum 8 $RS $EXTRA > "$LOG" 2>&1
    ;;
  yolo11)
    MODE2=$([ "$MODE" = smoke ] && echo smoke || echo train)
    cd /home/wangcheng/project/new/portable_sam2_explicit_coarse/scripts/baselines
    CUDA_VISIBLE_DEVICES=$GPU $PY_CVT2 run_yolo11s_seg_whu1024_augalign.py \
      --mode $MODE2 --device 0 --dataset nwpu $([ "$MODE" = resume ] && echo --resume) > "$LOG" 2>&1
    ;;
  *)
    echo "未知 arm: $ARM"; exit 2;;
esac
RC=$?
echo "[nwpu-$MODE] arm=$ARM exit=$RC log=$LOG"
exit $RC
