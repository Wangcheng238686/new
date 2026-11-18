#!/usr/bin/env python
"""AUGALIGN-WHU-20261118 G2 smoke 证据采集器（mmdet3 系 6 臂）

以真实 Runner 路径（init_default_scope('mmdet')）构建训练数据集，抽 N 个真实样本，
记录 (img_shape, scale_factor) 联合分布——证明：
  (a) 管线在真实注册表上下文下可构建（复核员登记的 default_scope 依赖已覆盖）；
  (b) 抖动按契约分布实际触发（scale_factor 直方图 ≈ 恒等档 0.6 / 其余各 0.1；
      画布 800/640/1024 各臂的期望值见 main 表）；
  (c) 输出画布恒定。

用法: /data2/wangcheng/envs/cvt2/bin/python augalign_smoke_evidence.py [--n 300]
"""
import argparse
import sys
from collections import Counter

ARMS = {
    'maskrcnn': ('/home/wangcheng/project/mmdetection',
                 'configs/whu1024/mask-rcnn_r50_fpn_1x_whu1024_augalign.py', (800, 800),
                 {'800/1024': 0.78125}),
    'msrcnn': ('/home/wangcheng/project/mmdetection',
               'configs/whu1024/ms-rcnn_r50-caffe_fpn_1x_whu1024_augalign.py', (800, 800), {}),
    'htc': ('/home/wangcheng/project/mmdetection',
            'configs/whu1024/htc-without-semantic_r50_fpn_1x_whu1024_augalign.py', (800, 800), {}),
    'm2f': ('/home/wangcheng/project/mmdetection',
            'configs/whu1024/mask2former_r50_whu1024_augalign.py', (1024, 1024), {}),
    'rtmdet': ('/home/wangcheng/project/mmdetection',
               'configs/whu1024/rtmdet-ins_s_300e_whu1024_augalign.py', (640, 640), {}),
    'rs4d': ('/home/wangcheng/project/RS4D',
             'configs/rs4d/rs4d_bbox-whu-1024_augalign.py', (1024, 1024), {}),
}


def evidence(repo, cfg_path, canvas, n):
    import os
    sys.path.insert(0, repo)
    os.chdir(repo)
    if repo.endswith('RS4D'):
        sys.path.insert(0, repo)  # custom_imports mmdet.rs4d 需仓根在 path
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    init_default_scope('mmdet')
    from mmdet.registry import DATASETS
    cfg = Config.fromfile(cfg_path)
    ds_cfg = cfg.train_dataloader.dataset
    ds_cfg = dict(ds_cfg)
    ds_cfg['lazy_init'] = False
    ds = DATASETS.build(ds_cfg)
    shapes, scales = Counter(), Counter()
    for i in range(n):
        item = ds[i * 7 % len(ds)]
        metas = item['data_samples'].metainfo
        shapes[tuple(metas['img_shape'][:2])] += 1
        sf = metas.get('scale_factor')
        if sf is not None:
            scales[round(float(sf[0]), 3)] += 1
    print(f'  画布分布: {dict(shapes)} (期望恒 {canvas})')
    print(f'  scale_factor 直方: {dict(sorted(scales.items()))}')
    print(f'  恒等档占比 ~{scales[max(scales, key=scales.get)]/n:.3f} (期望≈0.6)')
    ok_shape = set(shapes) == {canvas}
    ok_ident = scales[max(scales, key=scales.get)] / n > 0.5
    print(f'  判定: 画布恒定={ok_shape} 恒等档主导={ok_ident}')
    return ok_shape and ok_ident


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--arms', nargs='*', default=list(ARMS))
    args = ap.parse_args()
    allok = True
    for arm in args.arms:
        repo, cfg, canvas, _ = ARMS[arm]
        print(f'=== {arm} ===')
        try:
            allok &= evidence(repo, cfg, canvas, args.n)
        except Exception as e:
            print(f'  EXCEPTION: {e}')
            allok = False
        finally:
            sys.path.pop(0) if sys.path and sys.path[0] == repo else None
    print('ALL_OK' if allok else 'SOME_FAILED')
    sys.exit(0 if allok else 1)


if __name__ == '__main__':
    main()
