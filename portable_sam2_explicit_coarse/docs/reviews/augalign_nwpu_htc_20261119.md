# G1 独立审核报告：AUGALIGN-NWPU v2.1 / HTC (w/o semantic) 臂

> 审核人：G1 独立子代理（mmdet3 系六臂重审；前任审核员 OOM 未留报告，本审核全部证据自行重采，未采信实现者自述）
> 日期：2026-11-19
> 契约依据：预注册 v2.0 修订（纯双翻转）+ NWPU 附则 v2.1（maskrcnn/msrcnn/htc 行 = Resize(1333,800,keep_ratio) 原样 + 双翻转）
> 被审仓库：`/home/wangcheng/project/mmdetection` @ **2d9f702**（工作树对 HEAD 干净：`git diff HEAD --quiet` 12 个待审文件全过）
> 待审文件：`configs/nwpu/htc-without-semantic_r50_fpn_1x_nwpu.py`（原，151 行）与 `configs/nwpu/htc-without-semantic_r50_fpn_1x_nwpu_augalign.py`（对齐，21 行）
> 环境：`/data2/wangcheng/envs/cvt2/bin/python`（mmengine 0.10.7 / mmcv 2.1.0 / mmdet 3.3.0 site-packages，同原 run 拓扑）。审核脚本 `/tmp/audit_nwpu_v21/`，未修改被审仓库。

## 1. 深对比（验证 1）— 通过

递归全叶键展平：orig=453 / aligned=459 叶；**差异键恰 3 个**：`train_pipeline`、`train_dataloader.dataset.pipeline`、`work_dir`——全在允许集；**允许集外零差异（UNEXPECTED_COUNT=0）**。叶级差异均在管线 list 内部（backend_args 显式默认值 + 新增第二翻转 + 位移 PackDetInputs）。

逐键继承一致（要点）：HTC 三段 bbox_head（Shared2FCBBoxHead ×3，target_stds 0.1/0.05/0.033 梯度、reg_class_agnostic=True）与三段 HTCMaskHead（首段 with_conv_res=False）num_classes=10 全部原样；SGD lr0.02 + bs4×accum4=有效16；schedule_1x（12ep, milestones[8,11]）；数据三 split（train 520 filter_cfg=None / val=test 同一 val json）、metainfo 10 类、CocoMetric bbox+segm、save_best='coco/segm_mAP'。

## 2. 管线语义（验证 2）— 通过

mmdet scope 下实际构建：原合并管线（链 nwpu → htc/htc-without-semantic_r50_fpn_1x_coco.py → coco_instance.py，HTC 基不覆写管线）`LoadImageFromFile → LoadAnnotations → Resize((1333,800),keep_ratio=True) → RandomFlip(0.5) → PackDetInputs`；对齐管线 `Load → LoadAnn(bbox+mask) → Resize((1333,800),keep_ratio=True,bilinear) → RandomFlip(0.5,h) → RandomFlip(0.5,v) → Pack`。**构建后 Resize 实例参数与原管线逐字相同**（scale=(1333,800)、keep_ratio=True、同 transform 类）——非方形 NWPU 图行为与原 run 按构造恒等。双翻转独立实例（`is not`），(0.5,h)/(0.5,v)；无其他增强；顺序 画布→h→v 符 C6。

## 3. NWPU 特查（验证 3）— 通过

数据侧与 maskrcnn 臂完全同构（同 ann/data_prefix/metainfo，深对比逐字）：520 train（全量非方形原生图）/ 130 val 兼任 test（test.ann_file==val.ann_file 恒等）/ 10 类 / filter_cfg=None；keep_ratio(1333,800) 在非方形图上的行为与原 run 一致（同 transform；本族 maskrcnn 臂同数据集实测：长≤1333 短≤800 零违规、画布变长 164 种/200、scale_factor 逐图确定——htc 数据管线逐字同一，证据可复用；两臂差异仅在模型头与 batch/accum，均在允许集外零差异中锁定）。

## 4. 运行时抽验

本臂未单独构池（内存纪律：一次一臂；本审核实际构池臂 = maskrcnn / rtmdet / rs4d，已超 ≥2 要求）。本臂数据管线与 maskrcnn 臂逐字同一（§1/§2），transform 类与参数同一，运行时行为由同构性覆盖；G2 smoke 将对每臂端到端实跑兜底。

## 5. 问题分级

| # | 级别 | 内容 | 处置 |
|---|---|---|---|
| N1 | 记录项 | `LoadImageFromFile.backend_args` 显式(原)/缺省(对齐)=同默认值 | 备查 |
| N2 | 记录项 | NWPU 无语义标注 → 采用官方 without-semantic 变体（原 run 同款，非对齐引入） | 备查 |

**阻断：无。**

## 6. 结论

差异恰为预期 3 键；管线 = 原 Resize(1333,800,keep_ratio) 逐字 + 双独立 0.5 翻转；HTC 级联头/调度/选模/数据协议逐键继承；NWPU 特查同构成立。同意进入 G2 smoke。

VERDICT: PASS
