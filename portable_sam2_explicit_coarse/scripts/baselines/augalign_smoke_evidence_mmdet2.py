#!/usr/bin/env python
"""AUGALIGN-WHU-20261118 G2 smoke 证据采集器（mmdet2 系：RSIISN）

mm2 环境专用：以真实 mmdet2 build_dataset 路径构建对齐训练集，抽 N 个真实样本，
记录 (img_shape, scale_factor) 联合分布——证明 B1 修复后的自举在数据集构建路径
同样生效、抖动按契约分布触发、画布恒 800²。

用法: /data2/wangcheng/envs/mm2/bin/python augalign_smoke_evidence_mmdet2.py [--n 300]
"""
import argparse
from collections import Counter

CFG = '/home/wangcheng/project/RSIISN/configs/whu1024/rsiisn_cascade_swinT_whu1024_augalign.py'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300)
    args = ap.parse_args()

    from mmcv import Config
    from mmdet.datasets import build_dataset

    cfg = Config.fromfile(CFG)  # 含 {{fileDirname}} 双层 dirname 自举（B1 修复）
    ds = build_dataset(cfg.data.train)
    shapes, scales = Counter(), Counter()
    for i in range(args.n):
        item = ds[i * 7 % len(ds)]
        metas = item['img_metas'].data
        shapes[tuple(metas['img_shape'][:2])] += 1
        sf = metas.get('scale_factor')
        if sf is not None:
            scales[round(float(sf[0]), 3)] += 1
    print(f'画布分布: {dict(shapes)} (期望恒 (800, 800))')
    print(f'scale_factor 直方: {dict(sorted(scales.items()))}')
    ident = scales[max(scales, key=scales.get)] / args.n
    print(f'恒等档占比 ~{ident:.3f} (期望≈0.6)')
    ok = set(shapes) == {(800, 800)} and ident > 0.5
    print('判定:', 'OK' if ok else 'FAILED')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
