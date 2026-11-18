#!/usr/bin/env python
"""AUGALIGN-WHU-20261118: YOLO11s-seg 增强对齐臂（A 系五元组）

预注册: portable_sam2_explicit_coarse/docs/evidence/
        whu1024_baseline_aug_alignment_prereg_20261118.md (v1.2/v1.3)

契约: C2 hflip p=0.5 + C3 vflip p=0.5（两枚独立骰子）
      C4 重采样抖动 p=0.5 → 五档 ±12.5%（YOLO 工作画布 640 → {560,600,640,680,720}）
      → 回缩 640² —— 坐标净恒等，净效应=双线性重采样退化（与 Ours 语义等价：
      Ours 在原生 1024 空间抖动后回缩；YOLO 加载即缩至 640，故在 640 工作空间
      等比抖动，v1.3 预注册修订登记）
      C1 画布 640²（原 run imgsz=640 不变）；C5 其余全关（mosaic/HSV/translate/
      erasing/bgr/auto_augment 均 0 或 False，本管线从零拼装不走 v8_transforms）

用法:
  python run_yolo11s_seg_whu1024_augalign.py --mode train  --device 0
  python run_yolo11s_seg_whu1024_augalign.py --mode smoke  --device 0   # 2ep 快跑
  python run_yolo11s_seg_whu1024_augalign.py --mode verify-aug          # 合成分布认证
"""
import argparse
import copy

import cv2
import numpy as np

DATA_YAML = '/data1/wangcheng/dataset/WHU/yolo_seg/data.yaml'
WEIGHTS = '/home/wangcheng/project/new/yolo11s-seg.pt'
PROJECT = '/data1/wangcheng/checkpoint/whu1024_baselines/augalign/yolo11seg'
NAME = 'yolo11s_seg_whu1024_augalign'
CANVAS = 640
JITTER_SCALES = (560, 600, 640, 680, 720)


class AugAlignResampleJitter:
    """p=0.5 门控的五档重采样往返（坐标恒等，仅插值退化）。"""

    def __init__(self, prob=0.5, scales=JITTER_SCALES):
        self.prob = prob
        self.scales = scales

    def __call__(self, labels):
        if np.random.rand() >= self.prob:
            return labels
        s = int(np.random.choice(self.scales))
        im = labels['img']
        h0, w0 = im.shape[:2]  # WHU 方图 h0==w0==640
        im = cv2.resize(im, (s, s), interpolation=cv2.INTER_LINEAR)
        im = cv2.resize(im, (w0, h0), interpolation=cv2.INTER_LINEAR)
        labels['img'] = im
        # 坐标恒等：instances 不做任何变换
        return labels


class AugAlignFlips:
    """hflip/vflip 两枚独立骰子（镜像 ultralytics 自家 RandomFlip 的实例处理）。"""

    def __init__(self, hprob=0.5, vprob=0.5):
        self.hprob = hprob
        self.vprob = vprob

    def __call__(self, labels):
        im = labels['img']
        h, w = im.shape[:2]
        inst = labels['instances']
        inst.convert_bbox(format='xywh')
        if np.random.rand() < self.hprob:
            im = np.ascontiguousarray(np.fliplr(im))
            inst.fliplr(w)
        if np.random.rand() < self.vprob:
            im = np.ascontiguousarray(np.flipud(im))
            inst.flipud(h)
        labels['img'] = im
        return labels


def build_dataset_classes():
    from ultralytics.data.augment import Compose, LetterBox
    from ultralytics.data.dataset import YOLODataset

    class AugAlignYOLODataset(YOLODataset):
        """训练期替换 v8_transforms 全家为 A 系五元组；val/test 路径原样。"""

        def build_transforms(self, hyp=None):
            if not self.augment:
                return super().build_transforms(hyp)
            tfs = Compose([
                AugAlignResampleJitter(),
                LetterBox(new_shape=(self.imgsz, self.imgsz)),
                AugAlignFlips(),
            ])
            tfs.append(self.format_class(
                bbox_format='xywh',
                normalize=True,
                return_mask=self.use_segments,
                return_keypoint=self.use_keypoints,
                return_obb=self.use_obb,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio,
                mask_overlap=hyp.overlap_mask,
                bgr=0.0,
            ))
            return tfs

    return AugAlignYOLODataset


def build_trainer_class():
    from ultralytics.models.yolo.segment.train import SegmentationTrainer
    from ultralytics.utils import colorstr
    from ultralytics.utils.torch_utils import de_parallel

    AugAlignYOLODataset = build_dataset_classes()

    class AugAlignSegTrainer(SegmentationTrainer):
        """build_dataset 换 AugAlignYOLODataset，其余逐键继承官方 SegmentationTrainer。"""

        def build_dataset(self, img_path, mode='train', batch=None):
            gs = max(int(de_parallel(self.model).stride.max()), 32)
            return AugAlignYOLODataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=mode == 'train',
                hyp=copy.copy(self.args),
                rect=mode == 'val',
                cache=self.args.cache or None,
                single_cls=self.args.single_cls or False,
                stride=gs,
                pad=0.0 if mode == 'train' else 0.5,
                prefix=colorstr(f'{mode}: '),
                task=self.args.task,
                classes=self.args.classes,
                data=self.data,
                fraction=1.0,
            )

    return AugAlignSegTrainer


def run_train(smoke, device):
    from ultralytics import YOLO
    trainer_cls = build_trainer_class()
    model = YOLO(WEIGHTS)
    model.train(
        data=DATA_YAML,
        epochs=2 if smoke else 100,
        batch=16,
        imgsz=CANVAS,
        seed=0,
        device=device,
        project=PROJECT,
        name=NAME + ('_smoke' if smoke else ''),
        exist_ok=True,
        trainer=trainer_cls,
        # C5 禁用清单：ultralytics 自有增强全部关闭（翻转由 AugAlignFlips 实现）
        mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0, erasing=0.0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, bgr=0.0,
        degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
        fliplr=0.0, flipud=0.0, multi_scale=False,
        plots=False,
        workers=8,
        patience=100,
        val=not smoke,
    )


def run_verify_aug():
    """合成分布认证（与其他臂同款口径）。"""
    from ultralytics.utils.instance import Instances
    N = 3000
    cnt = {'none': 0, 'h': 0, 'v': 0, 'hv': 0}
    badshape = 0
    jit = 0
    for i in range(N):
        np.random.seed(200000 + i)
        img = np.zeros((CANVAS, CANVAS, 3), np.uint8)
        img[:CANVAS // 2, :CANVAS // 2] = 255
        inst = Instances(
            bboxes=np.array([[100., 100., 500., 500.]]),
            segments=np.array([[[100, 100], [500, 100], [500, 500], [100, 500]]], dtype=np.float32),
            bbox_format='xyxy', normalized=False,
        )
        labels = {'img': img.copy(), 'instances': inst}
        before = img.copy()
        labels = AugAlignResampleJitter()(labels)
        if not np.array_equal(labels['img'], before):
            jit += 1
        labels['img'] = labels['img']  # (LetterBox 方图恒等，此处省略)
        labels = AugAlignFlips()(labels)
        out = labels['img']
        if out.shape[:2] != (CANVAS, CANVAS):
            badshape += 1
        q = CANVAS // 4
        tl = out[:q, :q].mean(); br = out[-q:, -q:].mean()
        tr = out[:q, -q:].mean(); bl = out[-q:, :q].mean()
        if tl > 200: cnt['none'] += 1
        elif br > 200: cnt['hv'] += 1
        elif tr > 200: cnt['h'] += 1
        elif bl > 200: cnt['v'] += 1
        # bbox 宽恒 400（坐标恒等；翻转换过 xywh，先转回 xyxy 再量宽）
        labels['instances'].convert_bbox(format='xyxy')
        w = float(labels['instances'].bboxes[0][2] - labels['instances'].bboxes[0][0])
        if abs(w - 400.0) > 1.0:
            badshape += 1
    print(f"YOLO 增强认证: 抖动触发率~{jit/N:.3f}(期望0.4) "
          f"翻转 none~{cnt['none']/N:.3f} h~{cnt['h']/N:.3f} v~{cnt['v']/N:.3f} "
          f"hv~{cnt['hv']/N:.3f}(期望各0.25) 形状/宽度违规 {badshape}/{N}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['train', 'smoke', 'verify-aug'], default='verify-aug')
    ap.add_argument('--device', default='0')
    args = ap.parse_args()
    if args.mode == 'verify-aug':
        run_verify_aug()
    else:
        run_train(smoke=args.mode == 'smoke', device=args.device)
