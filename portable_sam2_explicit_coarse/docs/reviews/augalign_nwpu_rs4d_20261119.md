# G1 独立审核报告：AUGALIGN-NWPU v2.1 / RS4D-box 臂

> 审核人：G1 独立子代理（mmdet3 系六臂重审；前任审核员 OOM 未留报告，本审核全部证据自行重采，未采信实现者自述）
> 日期：2026-11-19
> 契约依据：预注册 v2.0 修订（纯双翻转）+ NWPU 附则 v2.1（m2f/rs4d 行 = 固定 (1024,1024) keep_ratio=False，"原 LSJ 名义分辨率 1024（与 WHU 对齐臂同款）"）
> 被审仓库：`/home/wangcheng/project/RS4D` @ **a109e64**（`git diff HEAD --quiet` 两待审文件均干净；本 commit 唯一新增 = 对齐 config 22 行；原 config `rs4d_bbox-nwpu-1024.py` 已在更早提交入库）
> 待审文件：`configs/rs4d/rs4d_bbox-nwpu-1024.py`（原，151 行）与 `configs/rs4d/rs4d_bbox-nwpu-1024_augalign.py`（对齐，22 行）
> 环境：`/data2/wangcheng/envs/cvt2/bin/python` + **PYTHONPATH=RS4D 仓根**（真实拓扑复刻 run_rs4d_nwpu.sh L75-76：cwd=仓根 + export PYTHONPATH；`import mmdet` 实测解析到 RS4D fork `/home/wangcheng/project/RS4D/mmdet/__init__.py`；注意 mmengine 0.10.7 的 `Config.fromfile` 会执行 custom_imports → 无 PYTHONPATH 时 config 无法载入，审核与运行均须保持该拓扑）。审核脚本 `/tmp/audit_nwpu_v21/`，未修改被审仓库。

## 1. 深对比（验证 1）— 通过

PYTHONPATH 拓扑下双 `Config.fromfile`（链：augalign → rs4d_bbox-nwpu-1024 → _base_/samseg-maskrcnn.py），递归全叶键展平：orig=429 / aligned=419 叶；**取值不同的键 5 个**：`train_pipeline`/`train_dataloader.dataset.pipeline` 的 `[3].type RandomResize→RandomFlip`、`[4].type RandomCrop→Resize` + `work_dir`——全部在允许集；**允许集外零差异（UNEXPECTED_COUNT=0）**。

逐键继承一致（要点）：`custom_imports=['mmdet.rs4d']`（NWPUInsSegDataset 注册入口）、SAMSegMaskRCNN+RSMamba(base,24 层)+RSFPN 全树 num_classes=10、**BatchFixedSizePad(1024) batch_augments + DetDataPreprocessor(pad_size_divisor=32, pad_mask=True)**（base 的 1024 恒等尾段，两侧同）、AdamW lr9.2224e-5 wd0.05、800ep + LinearLR warmup50 + CosineAnnealing(eta_min=1e-3x)、AmpOptimWrapper(bfloat16)、bs8 单卡、train 520（NWPUInsSegDataset 无 filter_cfg=全量）/ val=test 同一 val json、CocoMetric bbox+segm、save_best='coco/segm_mAP' rule greater、test_pipeline（Resize(1024,keep_ratio)+Pad+LoadAnn+Pack）逐字。

## 2. 管线语义（验证 2）— 通过（附 S1 顺序登记）

RS4D fork mmdet scope 下实际构建对齐管线（注册表实证，`mmdet from: /home/wangcheng/project/RS4D/mmdet/__init__.py`）：
`LoadImageFromFile(to_float32=True) → LoadAnnotations(bbox+mask) → RandomFlip(0.5,'horizontal') → RandomFlip(0.5,'vertical') → Resize(scale=(1024,1024), keep_ratio=False) → FilterAnnotations(min_gt_bbox_wh=(1e-5,1e-5), by_mask=True) → PackDetInputs`

- 固定 1024 方画布 + 双独立翻转（`f1 is not f2`，(0.5,h)/(0.5,v)）+ Filter（参数与原 LSJ 管线尾段逐字同）；原 LSJ 块（RandomResize(1024,0.1–2.0,keep_ratio)+RandomCrop(1024,absolute,recompute_bbox,allow_negative_crop)）整体移除——恰为附则 rs4d 行约定，且对齐 config 头注释如实写明"原 LSJ…替换为固定 1024 方画布…Filter 保留"（与 m2f/rtmdet 臂的失准注释不同，本臂注释准确）。
- **S1（顺序偏差登记）**：双翻转在 Resize 之前（C6 字面为画布→h→v；WHU 已过审同臂为 Resize→flips）。缓解情节：原 LSJ 管线 RandomFlip 本就在首位（基座 samseg-maskrcnn L189，index 2、LSJ 之前），对齐版把翻转块留在原位、仅替换 LSJ 为固定画布——是附则"仅把增强项换成 hflip+vflip"对 flip-first 管线最贴字面的读法。独立交换性实证（非方形 391×683 合成 + BitmapMasks + 真实 RandomFlip(1.0) 双向强制，路径 A=[h,v,Resize] vs B=[Resize,h,v]）：**图像逐位相等、bbox 最大偏差 1.53e-05 px、掩码 NEAREST 边界差 ≤1 级占 0.19% 像素**——与预注册"翻转与缩放可交换"一致，分布语义等价。判非阻断（§5）。

## 3. NWPU 特查（验证 3）— 通过（附登记）

`NWPUInsSegDataset`（mmdet/rs4d/datasets.py L5-13）METAINFO 10 类，与五臂 metainfo 逐字同序；数据三 split 同 ann 族（train 520 / val=test 同一 val json，运行时实测 §4）；**运行前置项均在位**：蒸馏初始化 `models.py:1157` 硬编码路径 model_parameterskk.pth（47,083,180 B 存在）、hf_sam_pretrain ckpt sam_vit_base/pytorch_model.bin（375,050,165 B 存在）——与原 run 同一未改文件（bac79c8 已固化）。非方形原生图 + 固定 1024 画布 = 各向异性拉伸（实测 scale_factor 两轴独立，如 (1.444,2.860)）——附则明文口径；与原 run LSJ 行为有意不同（附则表授权替换）。

## 4. 真实数据运行时抽验（验证 4，本臂实测）— 通过

单臂单进程（内存纪律：构建→200 样本→del+gc→退出；PYTHONPATH 拓扑），seed 20261122：

- 构建成功：**NWPUInsSegDataset** len=**520**、10 类 metainfo、含空格路径 `/data1/wangcheng/dataset/NWPU VHR-10 dataset/coco_split/NWPU_instances_train.json` 读写正常；ann json images=520 categories=10；原生非方形 520/520。
- **翻转实际发生**：h=105/200=0.525、v=103/200=0.515、both=52、none=44；独立性 χ²(df=3)=0.346（临界 7.815@0.05）；同 index 8 次抽取翻转状态四态均出现 [(T,F),(F,F),(T,T),(T,F),(F,F),(F,F),(F,T),(T,T)]。
- 画布：出画布 **1 种 = (1024,1024)**（200/200）；scale_factor 200 个不同值（逐图确定、两轴独立，无抖动分支）；BitmapMasks 掩码与画布同步 200/200。
- `test_dataloader.dataset.ann_file == val_dataloader.dataset.ann_file` = True。

## 5. 问题分级

| # | 级别 | 内容 | 处置 |
|---|---|---|---|
| S1 | 非阻断（契约字面偏差，语义已证等价） | 双翻转在 Resize 之前（C6 字面/WHU 同臂为 Resize 先；翻转首位 = 本臂原管线翻转原位，属"仅换增强项"最贴字面读法）。交换性独立实证：图像逐位等、bbox ≤1.53e-05 px、掩码 ≤1px 边界差 0.19% 像素 | G3 前与 m2f/rtmdet 臂同处置：预注册备注或 config 调序，二选一 |
| N1 | 记录项 | `Config.fromfile` 执行 custom_imports → 任何离线工具载入本 config 均须 PYTHONPATH=RS4D 仓根（与原 run 拓扑一致，非缺陷；登记防患） | 备查 |
| N2 | 记录项 | 固定 1024 画布在非方形图为各向异性拉伸（附则明文口径，"与 WHU 对齐臂同款"在 WHU 方图上退化为恒等）；论文口径知悉 | 结果表脚注 |
| N3 | 记录项 | 蒸馏初始化路径硬编码（models.py:1157，原 run 同款未改，bac79c8 固化）；跨机复现需带该 ckpt | 备查（沿袭 WHU 侧登记） |
| N4 | 记录项 | base 的 BatchFixedSizePad(1024) batch_augment 在对齐管线固定 1024² 画布上为恒等（两侧同、无第二变量） | 备查 |

**阻断：无。**

## 6. 结论

差异恰为预期键集（允许集外零差异，800ep 调度/AMP/蒸馏初始化/选模逐键继承）；管线 = 固定 1024² 画布 + 双独立 0.5 翻转 + Filter 尾段，附则 rs4d 行约定逐项落地且头注释如实；真实数据 520/10类/val=test/翻转独立/画布恒定/运行前置项在位全部实测通过；S1 顺序偏差登记并给处置选项。同意进入 G2 smoke。

VERDICT: PASS
