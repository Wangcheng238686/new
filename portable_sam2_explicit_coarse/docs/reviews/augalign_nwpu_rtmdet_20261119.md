# G1 独立审核报告：AUGALIGN-NWPU v2.1 / RTMDet-Ins-S 臂

> 审核人：G1 独立子代理（mmdet3 系六臂重审；前任审核员 OOM 未留报告，本审核全部证据自行重采，未采信实现者自述）
> 日期：2026-11-19
> 契约依据：预注册 v2.0 修订（纯双翻转）+ NWPU 附则 v2.1（rtmdet 行 = 固定 (640,640) keep_ratio=False + Pad，"方法原生 640（与 WHU 对齐臂同款；无 resize 会让 NWPU 大图溢出 Pad）"）
> 被审仓库：`/home/wangcheng/project/mmdetection` @ **2d9f702**（工作树对 HEAD 干净）
> 待审文件：`configs/nwpu/rtmdet-ins_s_300e_nwpu.py`（原，92 行）与 `configs/nwpu/rtmdet-ins_s_300e_nwpu_augalign.py`（对齐，47 行）
> 环境：`/data2/wangcheng/envs/cvt2/bin/python`（mmengine 0.10.7 / mmcv 2.1.0 / mmdet 3.3.0 site-packages，同原 run 拓扑）。审核脚本 `/tmp/audit_nwpu_v21/`，未修改被审仓库。

## 1. 深对比（验证 1）— 通过

递归全叶键展平：orig=490 / aligned=444 叶；差异全部落在允许集 `{train_pipeline, train_pipeline_stage2, train_dataloader.dataset.pipeline, work_dir, custom_hooks}` 内，**允许集外零差异（UNEXPECTED_COUNT=0）**。

- **custom_hooks 逐字核验（任务专项）**：两侧 hooks 序列均为 `[EMAHook, PipelineSwitchHook]`；**EMAHook dict 完全相等**（`ExpMomentumEMA`、**momentum=3.125e-06**、update_buffers=True、priority=49）；**switch_epoch=280 两侧相同**；对齐版 `switch_pipeline == 对齐 train_pipeline_stage2`（绑定成立），且 **对齐 stage1 == stage2**（两段逐字同构，PipelineSwitchHook@280ep 切换后行为不变 = 无害 no-op，与 WHU 对齐臂同款处理）。差异仅 switch 指向内容（原指向基座 LSJ/mosaic stage2，对齐指向同构双翻转管线）——恰为任务允许的"switch 指向"项。
- 原 stage1（基座合并，11 项）：Load → LoadAnn(poly2mask=False) → CachedMosaic → RandomResize(1280,0.5–2.0) → RandomCrop(640) → YOLOXHSV → RandomFlip(0.5) → Pad(640,114) → CachedMixup → Filter(1,1) → Pack；原 stage2 为去 mosaic/mixup 版（9 项）。对齐版两段整体替换。
- 其余逐键继承一致（要点）：AdamW lr0.004 wd0.05（norm/bias 免 decay）、300ep + cosine（eta_min 0.05x，warmup 1000）、bs4×accum64=有效256、auto_scale_lr off（base 256）、bbox_head num_classes=10、CheckpointHook interval=10 max_keep_ckpts=3 save_best='coco/segm_mAP'、val bs5 test_mode=True、train 520 filter_cfg=None / val=test 同一 val json、metainfo 10 类、test_cfg max_per_img=100（协议 maxDets 100）。

## 2. 管线语义（验证 2）— 通过（附 S1 顺序登记）

mmdet scope 下实际构建（两段各自断言，均通过）：
`LoadImageFromFile → LoadAnnotations(with_bbox, with_mask, poly2mask=False) → RandomFlip(0.5,'horizontal') → RandomFlip(0.5,'vertical') → Resize((640,640), keep_ratio=False, bilinear) → FilterAnnotations(min_gt_bbox_wh=(1,1), by_mask=False) → Pad(size=(640,640), pad_val=img=(114,114,114)) → PackDetInputs`

- 固定 640 画布 + 双独立翻转（`f1 is not f2`）+ Filter(1,1)（官方 rtmdet 参数原样）+ Pad(640,114)（方法尾段原样；Resize 已产 640²，Pad 为无害 no-op，运行时实测画布 200/200 恒 (640,640)）；poly2mask=False 保持（掩码为 PolygonMasks，Resize 线性缩放顶点、翻转镜像顶点——无 NEAREST 栅格化）；mosaic/mixup/HSV/RandomResize/RandomCrop 全部移除（C4'/C5）。
- **S1（顺序偏差登记）**：双翻转在 Resize 之前（C6 字面为画布→h→v；WHU 已过审同臂为 Resize→flips；本臂原管线翻转位于 resize/crop **之后**——翻转位置发生了移动，非"原位保留"）。独立交换性实证（非方形 391×683 合成 + BitmapMasks + 真实 RandomFlip(1.0) 强制翻转）：图像逐位相等、bbox 最大偏差 3.81e-05 px、掩码边界差 ≤1 级占 0.30% 像素——与预注册"翻转与缩放可交换"一致，分布语义等价。判非阻断（§5）。注意：poly2mask=False 管线下 S1 对本臂掩码（PolygonMasks 线性几何）严格可交换，上述 BitmapMasks 实证为其上界噪声。

## 3. NWPU 特查（验证 3）— 通过（附登记）

520 train / 130 val 兼任 test / 10 类 / filter_cfg=None（运行时实测，见 §4）。非方形原生图 + 固定 640 画布 = 各向异性拉伸（实测 scale_factor 两轴独立，如 (0.657,0.853)/(0.598,0.900)），Pad 不改变画布——附则明文口径（"无 resize 会让 NWPU 大图溢出 Pad"的解法）；与原 run（RandomResize+RandomCrop 640）行为有意不同（附则表授权替换）。头注释"resize 约定与原 run 逐字一致"措辞失准（同 m2f 臂 N2，纯文档）。

## 4. 真实数据运行时抽验（验证 4，本臂实测）— 通过

单臂单进程（内存纪律：构建→200 样本→del+gc→退出），seed 20261121：

- 构建成功：CocoDataset len=**520**、10 类 metainfo、含空格 ann 路径正常、filter_cfg=None；ann json categories=10；原生非方形 520/520。
- **翻转实际发生**：h=98/200=0.490、v=102/200=0.510、both=47、none=47；独立性 χ²(df=3)=0.711（临界 7.815@0.05）；同 index 8 次抽取翻转状态四态均出现 [(F,T),(F,F),(F,T),(T,T),(T,F),(F,T),(T,F),(T,T)]。
- 画布：出画布 **1 种 = (640,640)**（200/200，Pad no-op 证实）；scale_factor 199 个不同值（逐图确定、两轴独立，无抖动分支）；PolygonMasks 掩码与画布同步 200/200。
- `test_dataloader.dataset.ann_file == val_dataloader.dataset.ann_file` = True。

## 5. 问题分级

| # | 级别 | 内容 | 处置 |
|---|---|---|---|
| S1 | 非阻断（契约字面偏差，语义已证等价） | 双翻转在 Resize 之前（C6 字面/WHU 同臂为 Resize 先；本臂原管线翻转在 resize 后=位置有移动）。交换性独立实证图像逐位等、bbox ≤3.81e-05 px、掩码（BitmapMasks 上界）≤1px 差 0.30% 像素；PolygonMasks 几何严格可交换 | G3 前与 m2f 臂同处置：预注册备注或 config 调序，二选一 |
| N1 | 记录项 | `LoadImageFromFile.backend_args` 显式(原)/缺省(对齐)=同默认值；PackDetInputs meta_keys 原版显式列表(基座)/对齐缺省=同默认值 | 备查 |
| N2 | 记录项（文档） | 头注释"resize 约定与原 run 逐字一致"失准（本臂为附则表授权的替换：RandomResize+Crop → 固定 640²+Pad） | G3 前修正注释 |
| N3 | 记录项 | CSPNeXt 预训练权重由启动脚本 EXTRA_OPTS `--cfg-options` 覆盖（原/对齐 run 等同适用，run_mmdet_nwpu.sh L36 单臂共享） | G3 启动确认沿用 |
| N4 | 记录项 | 固定 640 画布在非方形图为各向异性拉伸（附则明文）；论文口径知悉 | 结果表脚注 |

**阻断：无。** EMAHook(3.125e-06)/switch_epoch=280/两段同构/switch 指向全部逐字或按允许项成立。

## 6. 结论

差异恰为预期键集（管线两段+绑定+work_dir+custom_hooks switch 指向；允许集外零差异）；EMA/PipelineSwitch 协议逐字继承、两段同构；管线 = 固定 640²+双独立 0.5 翻转+Filter/Pad 尾段+poly2mask=False；真实数据 520/10类/val=test/翻转独立/画布恒定实测通过；S1 顺序偏差登记并给处置选项。同意进入 G2 smoke。

VERDICT: PASS
