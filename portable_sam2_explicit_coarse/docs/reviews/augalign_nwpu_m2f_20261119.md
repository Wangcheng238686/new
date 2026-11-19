# G1 独立审核报告：AUGALIGN-NWPU v2.1 / Mask2Former 臂

> 审核人：G1 独立子代理（mmdet3 系六臂重审；前任审核员 OOM 未留报告，本审核全部证据自行重采，未采信实现者自述）
> 日期：2026-11-19
> 契约依据：预注册 v2.0 修订（纯双翻转）+ NWPU 附则 v2.1（m2f/rs4d 行 = 固定 (1024,1024) keep_ratio=False，"原 LSJ 名义分辨率 1024（与 WHU 对齐臂同款）"）
> 被审仓库：`/home/wangcheng/project/mmdetection` @ **2d9f702**（工作树对 HEAD 干净）
> 待审文件：`configs/nwpu/mask2former_r50_nwpu.py`（原，142 行）与 `configs/nwpu/mask2former_r50_nwpu_augalign.py`（对齐，22 行）
> 环境：`/data2/wangcheng/envs/cvt2/bin/python`（mmengine 0.10.7 / mmcv 2.1.0 / mmdet 3.3.0 site-packages，同原 run 拓扑）。审核脚本 `/tmp/audit_nwpu_v21/`，未修改被审仓库。

## 1. 深对比（验证 1）— 通过

递归全叶键展平：orig=431 / aligned=421 叶；**取值不同的键 5 个**：`train_pipeline`/`train_dataloader.dataset.pipeline` 的 `[3].type RandomResize→RandomFlip`、`[4].type RandomCrop→Resize` + `work_dir`——全部在允许集（管线 list 整体替换语义）；**允许集外零差异（UNEXPECTED_COUNT=0）**。

逐键继承一致（要点）：num_things_classes=10/num_stuff_classes=0/loss_cls.class_weight=[1.0]*10+[0.1]、AdamW lr1e-4 wd0.05（backbone×0.1）、IterBasedTrainLoop max_iters=39000 + MultiStepLR milestones[34690,37530]（300 NWPU epoch 等比调度）、interval=500（val/ckpt）、bs4×accum4、auto_scale_lr off、CheckpointHook by_epoch=False interval=500 max_keep_ckpts=3 save_last（**无 save_best——原 run 同款选模口径，对齐不改**，与 1x 族不同属方法自有协议）、train 520 filter_cfg=None / val=test 同一 val json test_mode=True、test_pipeline（Resize(1333,800)+LoadAnn+Pack）逐字、metainfo 10 类、data_preprocessor、vis_backends。

## 2. 管线语义（验证 2）— 通过（附 S1 顺序登记）

mmdet scope 下实际构建对齐管线（注册表实证）：
`LoadImageFromFile(to_float32=True) → LoadAnnotations(bbox+mask) → RandomFlip(0.5,'horizontal') → RandomFlip(0.5,'vertical') → Resize(scale=(1024,1024), keep_ratio=False, bilinear) → FilterAnnotations(min_gt_bbox_wh=(1e-5,1e-5), by_mask=True) → PackDetInputs`

- 固定 1024 方画布 + 双独立翻转（`f1 is not f2`，(0.5,h)/(0.5,v)）+ Filter（方法尾段，参数与原逐字同）；原 LSJ 块（RandomResize(1024,0.1–2.0,keep_ratio)+RandomCrop(1024,absolute,recompute_bbox,allow_negative_crop)）整体移除——恰为附则 m2f 行约定（LSJ 名义分辨率 1024 → 固定 1024²）。C4'/C5：无抖动/光度/裁剪/mosaic 残留。
- **S1（顺序偏差登记）**：双翻转置于 Resize **之前**，与预注册 C6 字面（画布→hflip→vflip）及 WHU 已过审同臂（Resize→flips→Filter）相反。独立交换性实证（非方形 391×683 合成图 + BitmapMasks + 真实 RandomFlip(prob=1.0) 双向强制翻转，路径 A=[h,v,Resize] vs 路径 B=[Resize,h,v]）：**图像逐位相等、bbox 最大偏差 1.53e-05 px（纯浮点舍入）、掩码 NEAREST 边界差 ≤1 级且仅占 0.19% 像素**——与预注册 §3 C6 自身的"翻转与缩放可交换"声明一致，增强分布语义等价。缓解情节：原 LSJ 管线中 RandomFlip 本就位于首位（index 2，LSJ 之前），对齐版将翻转块留在原位、仅替换 LSJ 为固定画布——是附则"仅把增强项换成 hflip+vflip"对 flip-first 管线最贴字面的读法。判非阻断（见 §5）。

## 3. NWPU 特查（验证 3）— 通过（附登记）

数据侧与 1x 族同 ann/metainfo（深对比逐字）：520 train / 130 val 兼任 test（test.ann_file==val.ann_file）/ 10 类 / filter_cfg=None。非方形原生图 + keep_ratio=False 固定方画布 = **各向异性拉伸**（如 scale_factor (0.963,1.736) 类，两轴独立）——附则明文选择的口径（"与 WHU 对齐臂同款"在 WHU 方形原生图上退化为恒等，NWPU 上表现为拉伸畸变）；与原 run LSJ（keep_ratio 缩放+裁剪）的 resize 行为**有意不同**（附则表授权替换，非逐字继承——头注释"resize 约定与原 run 逐字一致"措辞失准，见 N2）。运行时同构证据见 rs4d 臂（同 1024 固定画布管线族，本审核实际构池）：canvas 恒 (1024,1024) 200/200、masks 同步 200/200、翻转独立 0.5/0.5。

## 4. 运行时抽验

本臂未单独构池（内存纪律：一次一臂；实际构池臂 = maskrcnn / rtmdet / rs4d ≥2 要求已超）。本臂管线与 rs4d 臂仅数据集类/路径不同、transform 逐字同族（同为 to_float32+双翻转+Resize(1024²,kr=False)+Filter(1e-5,by_mask)+Pack，均实际构建断言通过）；G2 smoke 端到端兜底。

## 5. 问题分级

| # | 级别 | 内容 | 处置 |
|---|---|---|---|
| S1 | 非阻断（契约字面偏差，语义已证等价） | 双翻转在 Resize 之前（C6 字面为画布→h→v；WHU 同臂为 Resize 先）。交换性独立实证：图像逐位等、bbox ≤1.53e-05 px、掩码 ≤1px 边界差 0.19% 像素；预注册 C6 自注"翻转与缩放可交换"；且翻转首位即原 LSJ 管线的翻转原位。不违反 C2/C3/C4'/C5 与附则 resize 表 | **G3 发射前二选一**：(a) 预注册追加一行 NWPU 顺序备注（flip-first = 原管线翻转原位）留档；或 (b) 对齐 config 调整为 Resize→flips 与 WHU 同字面。当前按语义等价放行 G2 |
| N1 | 记录项 | 对齐管线保留 `LoadImageFromFile(to_float32=True)`（方法自有，两侧同） | 备查 |
| N2 | 记录项（文档） | 对齐 config 头注释"resize 约定与原 run 逐字一致"失准——本臂 resize 为附则表授权的**替换**（LSJ→固定 1024²），非逐字保留（该措辞仅对 1x 族成立）；纯注释瑕疵无行为影响 | G3 前顺手修正注释 |
| N3 | 记录项 | 固定方画布在 NWPU 非方形图上为各向异性拉伸（附则明文口径）；论文表述"固定 1024 画布+双向翻转"时应知悉 | 结果表脚注 |

**阻断：无。**

## 6. 结论

差异恰为预期键集（允许集外零差异，39000-iter 调度/选模/数据逐键继承）；管线 = 固定 1024² 画布 + 双独立 0.5 翻转 + Filter 尾段，附则 m2f 行约定逐项落地；S1 顺序偏差经独立交换性实证语义等价（登记并给出 G3 前处置选项）；NWPU 特查成立。同意进入 G2 smoke。

VERDICT: PASS
