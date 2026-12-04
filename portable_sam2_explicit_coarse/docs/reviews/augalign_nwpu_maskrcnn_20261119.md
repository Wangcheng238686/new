# G1 独立审核报告：AUGALIGN-NWPU v2.1 / Mask R-CNN 臂

> 审核人：G1 独立子代理（mmdet3 系六臂重审；前任审核员 OOM 未留报告，本审核全部证据自行重采，未采信实现者自述）
> 日期：2026-11-19
> 契约依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.0 修订（纯双翻转，C4' 抖动移除）+ NWPU 扩展附则 v2.1（maskrcnn/msrcnn/htc 行 = Resize(1333,800,keep_ratio) 原样 + 双翻转）
> 被审仓库：`/home/wangcheng/project/mmdetection` @ **2d9f702**（git status：configs/nwpu 工作树对 HEAD 逐文件干净，实测 `git diff HEAD --quiet` 12 文件全过；本 commit 新入库 5 原 config + 5 对齐 config，scnet 原 config 同 commit 入库但无对齐版——与预注册 §4 排除一致）
> 待审文件：`configs/nwpu/mask-rcnn_r50_fpn_1x_nwpu.py`（原，75 行）与 `configs/nwpu/mask-rcnn_r50_fpn_1x_nwpu_augalign.py`（对齐，22 行）
> 环境：`/data2/wangcheng/envs/cvt2/bin/python`（py3.9.18 / mmengine 0.10.7 / mmcv 2.1.0 / mmdet 3.3.0 site-packages——与原 NWPU run 同拓扑：launch 脚本 TRAIN_ENTRY 即 site-packages `.mim/tools/train.py`，config 自仓根 cwd 解析）。审核脚本 `/tmp/audit_nwpu_v21/{deepdiff.py,semantics.py,runtime_one.py}`，不在被审仓内，未修改被审仓库任何文件。

## 1. 深对比（验证 1）：除允许集外零差异 — 通过

mmengine `Config.fromfile` 双载入（原 config 链：nwpu → mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py → _base_/datasets/coco_instance.py + schedule_1x + default_runtime），递归展平全部叶键（dict 按键、list 按下标）：

- 叶键数 orig=363 / aligned=369；**取值不同的键恰 3 个**：`train_pipeline`、`train_dataloader.dataset.pipeline`、`work_dir`（augalign 专用目录）——全部在允许集内；**允许集外零差异（UNEXPECTED_COUNT=0）**。
- 叶级 only-in-orig 仅 `pipeline[0].backend_args=None`（原版显式写默认值 vs 对齐版缺省 = 同值，与 WHU 侧登记同款）；only-in-aligned 为管线内新增第二翻转的 `direction/prob` 键 + 位移后的 `PackDetInputs`——均在被替换管线 list 内部。
- 继承逐键一致的代表性键：SGD lr0.02 + accumulative_counts=2（bs8×2=有效16）+ auto_scale_lr.enable=False、schedule_1x（12ep, milestones[8,11]）、num_classes=10（bbox/mask head）、metainfo 10 类、train ann=NWPU_instances_train.json filter_cfg=None、val/test 同指 NWPU_instances_val.json、CocoMetric bbox+segm、save_best='coco/segm_mAP' rule greater max_keep_ckpts=5、val/test 管线、模型全树。

## 2. 管线语义（验证 2）：原 Resize 逐字 + 双独立翻转 — 通过

mmdet default scope 下按对齐 config 实际构建（注册表实证解析到 mmdet mask-aware 子类）：

- 原合并管线（coco_instance 基）：`LoadImageFromFile(backend_args=None) → LoadAnnotations(bbox+mask) → Resize(scale=(1333,800), keep_ratio=True) → RandomFlip(0.5, 默认horizontal) → PackDetInputs`。
- 对齐管线：`LoadImageFromFile → LoadAnnotations(with_bbox, with_mask) → Resize(scale=(1333,800), keep_ratio=True, interpolation='bilinear') → RandomFlip(0.5,'horizontal') → RandomFlip(0.5,'vertical') → PackDetInputs`。
- **Resize 逐字核验**：构建后实例参数 `scale=(1333,800) keep_ratio=True` 与原管线 Resize 完全相同（同一 transform 类、同参数、确定性无 RNG）——附则"原样"条款成立，非方形 NWPU 图上行为与原 run **按构造恒等**。
- 双 RandomFlip 为两个独立实例（`f1 is not f2` 实证），(0.5,h)/(0.5,v)；管线无任何抖动/光度/裁剪/mosaic 项（C4'/C5）。

## 3. NWPU 特查（验证 3）— 通过

真实 NWPU train split 全量核验（见 §4 运行时证据）：520/520 原生非方形图；ann json categories=10；metainfo 10 类与 id 顺序一致；`test_dataloader.dataset.ann_file == val_dataloader.dataset.ann_file`（val 130 兼任 test）；filter_cfg=None（520 全量不滤空）。keep_ratio 行为：200 样本输出画布 164 种（变长），**全部满足 长边≤1333 且 短边≤800（0 违规）**——与原 run 同款 Resize 的确定性 keep_ratio 语义（近方图短边 800 封顶、宽图长边 1333 封顶，实测例 (800,972)/(800,1029)/(799,1333)）；scale_factor 逐图确定（199 个不同值、每图重复抽取恒定），无抖动分支。

## 4. 真实数据运行时抽验（验证 4，本臂实测）— 通过

单臂单进程（内存纪律：构建→采样→del+gc→退出；`DATASETS.build` 于 `init_default_scope('mmdet')` 后执行；num_workers=0），N=200（seed 20261120）：

- 数据集构建：CocoDataset len=**520**，ann_file=（含空格路径）`/data1/wangcheng/dataset/NWPU VHR-10 dataset/coco_split/NWPU_instances_train.json` 读写正常；
- **翻转实际发生**：h=102/200=0.510、v=101/200=0.505、both=49、none=46；独立性 χ²(df=3)=0.504（临界 7.815@0.05）；同 index 连续 8 次抽取翻转状态 [(F,F),(T,T),(F,T),(T,T),(F,T),(F,F),(F,F),(T,F)]——四态均出现；
- 画布/掩码：出画布 164 种、0 违规（§3）；含实例样本 gt_masks 与 img 同画布 **200/200** 同步。

## 5. 问题分级

| # | 级别 | 内容 | 处置 |
|---|---|---|---|
| N1 | 记录项 | 对齐管线 `LoadImageFromFile` 未显式写 `backend_args=None`（原版显式）——即默认值，等价（WHU 侧同款登记） | 备查 |
| N2 | 记录项 | 对齐 work_dir 名沿用 `..._bs8ai2_augalign`（原 run 名去掉无后缀差异）——纯目录命名 | 备查 |

**阻断：无。** C6 顺序（画布→hflip→vflip）在本臂逐字满足；无 m2f/rs4d/rtmdet 的翻转前置问题。

## 6. 结论

深对比恰为预期 3 键（允许集外零差异）；管线 = 原 Resize(1333,800,keep_ratio) 逐字 + 双独立 0.5 翻转 + Pack，无其他增强；NWPU 非方形 keep_ratio 行为与原 run 按构造一致且实测 0 越界；520/10类/val兼任test 继承无误；真实数据 200 样本翻转独立 0.5/0.5 实证。同意进入 G2 smoke。

VERDICT: PASS
