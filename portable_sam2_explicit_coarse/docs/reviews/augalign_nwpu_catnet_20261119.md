# G1 独立审核报告：CATNet (CAT Mask R-CNN) NWPU 增强对齐臂（AUGALIGN v2.1 NWPU 扩展）

- 审核人：G1 独立子代理（独立执行，不采信实现者自述，全部结论以自验证据为准）
- 日期：2026-11-19
- 家族/臂：AUGALIGN-WHU-20261118 NWPU 扩展（v2.1）/ CATNet
- 被审仓库：`/home/wangcheng/project/CATNet`，HEAD = `cb9fb67`（`git rev-parse HEAD` 实测 =
  cb9fb67e74a7fce30961296e9bc57427668fdb76），与任务指定的 v2.1 提交一致；工作树干净
  （`git status --porcelain=v1 --untracked-files=all` 无任何输出）
- 被审文件（commit cb9fb67 = 恰好新增这 2 个文件，149 行，无夹带）：
  - 原始 config（本次入库）：`/home/wangcheng/project/CATNet/configs/nwpu/cat_mask_rcnn_r50_3x_nwpu.py`（128 行）
  - 对齐 config：`/home/wangcheng/project/CATNet/configs/nwpu/cat_mask_rcnn_r50_3x_nwpu_augalign.py`（21 行）
- 预注册：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.0 修订 + NWPU 附则 v2.1
  （resize 表：catnet = Resize(1024,1024,keep_ratio) 逐字保留原样；v2.0 契约 = 纯双翻转 C2/C3 + C5 对角移除）
- WHU 侧同款已过审：`docs/reviews/augalign_whu_catnet_20261118.md`（方法论参照；v2.0 复审对象 2de55a6）
- 运行环境（实测）：`/data2/wangcheng/envs/cvt2/bin/python`，mmdet 3.3.0（site-packages）+ mmcv 2.1.0 +
  mmengine 0.10.7 + torch 2.8.0+cu128。真实启动拓扑（出处 `scripts/baselines/run_catnet_nwpu.sh` L30-31/L78-79）：
  cwd = CATNet 仓根、`PYTHONPATH=/home/wangcheng/project/CATNet`、入口 = site-packages
  `mmdet/.mim/tools/train.py`。审核实测复现该上下文（`env -u CUDA_VISIBLE_DEVICES PYTHONPATH=/home/wangcheng/project/CATNet`），
  并确认 sys.path 中无 `/home/wangcheng/project/mmdetection`。
- 审核中未修改被审仓库任何文件；审核脚本位于 `/tmp/augalign_nwpu_audit/`（catnet_diff.py / catnet_probe.py /
  catnet_maskdiag*.py / catnet_val.py），本报告为唯一落盘产出。

## 1. 审核方法

- 深对比：mmengine `Config.fromfile` 加载原/对齐两 config，递归展平全部叶键逐一 diff（catnet_diff.py）。
- 运行时验证：真实插件仓上下文（PYTHONPATH=CATNet + `init_default_scope('mmdet')` + custom_imports）构建对齐
  train_pipeline；在真实 NWPU train split（520 图）上以 spy 包装两个 RandomFlip 实例跑 400 样本统计掷币分布、
  逐次像素级翻转核验；强制 prob=1 的几何期望对照（bbox rot180 精确解 / 打包图像 rot180 逐位 / 打包掩码 rot180 IoU）。
- 源码核对：mmcv 2.1.0 `transforms/processing.py`（RandomFlip._choose_direction/_flip）、mmdet 3.3.0
  `datasets/transforms/transforms.py`（Resize/_resize_masks、RandomFlip._flip）、mmdet `structures/mask/structures.py`
  （BitmapMasks.rescale/flip）、mmdet `datasets/transforms/formatting.py`（PackDetInputs 不再翻掩码）。

## 2. 深对比：非管线键零差异（§验证 1）

双 config 全叶键扁平化 diff（实测输出）：

- `only_in_orig = []`，`only_in_align = []`；
- 取值不同的键**恰 3 个**：`train_pipeline`、`train_dataloader.dataset.pipeline`（同一对象注入）、`work_dir`
  （augalign 专用新目录，运行隔离所需）——与 WHU v2.0 复审的预期键集完全一致。

其余全部相等（逐项实测 equal=True）：`train_cfg`（max_epochs=36，schedule_3x：LinearLR warmup 500 iter +
MultiStepLR milestones[28,34]）、`param_scheduler`、`optim_wrapper`（SGD lr=0.01 momentum 0.9 wd 1e-4 +
`accumulative_counts=2`，bs4×累积2=有效8）、`auto_scale_lr.enable=False`、`default_hooks.checkpoint`
（interval 1 / max_keep 5 / **save_best='coco/segm_mAP'** rule greater save_last——选模机制与原 run 完全一致）、
`val_dataloader`/`test_dataloader`（130 图 val 兼任 test，同一 val json）、`val_evaluator`/`test_evaluator`
（CocoMetric bbox+segm）、`test_pipeline`、`metainfo`（10 类 NWPU VHR-10 类名）、`model`（DenseFPN/SCP/
HierarchicalRoIExtractor 全树）、`custom_imports`（经 `_base_/default_runtime.py` 继承 `['models','datasets']`）、
`default_scope`——36ep 调度、选模、数据注册全部逐键继承。

## 3. 增强块：resize 逐字保留 + 三向→双向（§验证 2）

- **原 Resize(1024,1024,keep_ratio=True) 逐字保留**：对齐 config train_pipeline 第 3 阶段与原 config 对应阶段
  **dict 级全等**（实测 `identical=True`：`{'type': 'Resize', 'scale': (1024, 1024), 'keep_ratio': True}`），
  含 keep_ratio=True 标志——与 NWPU 附则 resize 表「catnet = Resize(1024,1024,keep_ratio) 原样，原 run 同款」逐字吻合。
- **翻转替换恰为预期**：原 `RandomFlip(prob=0.75, direction=['horizontal','vertical','diagonal'])`（单币 0.75 +
  方向均匀，每方向边际 0.25；mmcv `processing.py` `single_ratio = prob/(len(direction_list)-1)` 分摊语义，同 WHU §2.2 附注）
  → 对齐 `RandomFlip(prob=0.5, direction='horizontal')` + `RandomFlip(prob=0.5, direction='vertical')` 两个独立实例。
  三向 0.75 → 双向 0.5 属 v2.0 契约内预期差异（C5 对角移除），无其他管线项增删。
- Load×2 与 PackDetInputs 阶段逐字相同（实测 identical=True）；对齐 config 除 train_pipeline、
  train_dataloader.dataset.pipeline 注入与 work_dir 外无任何其他内容。

## 4. 插件仓上下文注册表解析（§验证 2，site-packages mmdet3.3.0）

真实上下文（PYTHONPATH=CATNet、init_default_scope('mmdet')、导入 custom_imports models/datasets）下
`Compose(cfg.train_pipeline)` 构建成功，逐阶段类归属（实测）：

| 阶段 | 解析结果 |
|---|---|
| LoadImageFromFile | mmcv.transforms.loading |
| LoadAnnotations | mmdet.datasets.transforms.loading（site-packages 3.3.0） |
| Resize | mmdet.datasets.transforms.transforms（掩码感知子类） |
| RandomFlip(h) / RandomFlip(v) | mmdet.datasets.transforms.transforms（mmcv 子类） |
| PackDetInputs | mmdet.datasets.transforms.formatting |

`RandomApply`/`RandomChoiceResize` **不存在**（v1.x 抖动块在 v2.0 已移除，实测 present=False）。数据集经
`DATASETS.build` 解析为 **site-packages mmdet CocoDataset**（实测 `type(ds) is MdetCoco == True`，
train 520 图 / val 130 图）——CATNet 自带 datasets 模块（DIOR/HRSID/iSAID/VHR）注册不遮蔽 CocoDataset。

## 5. 真实 NWPU 数据实测（§验证 4）

真实 train split（`NWPU_instances_train.json`，520 图/3178 实例），spy 记录两个 RandomFlip 掷币，N=400（seed=20261119）：

- **掷币分布与独立性**：hflip 189/400=0.4725，vflip 185/400=0.4625；联合 {TT:95, TF:94, FT:90, FF:121}，
  h/v 独立性 χ²=2.323（df=1，99% 临界 6.63）——独立成立。
- **翻转实际发生（像素级）**：每次掷币触发时核验 `post == np.flip(pre, axis)`——hflip **189/189**、vflip **185/185**
  逐位相等，翻转真实发生且方向正确。
- **画布/resize 语义**：img_shape 共 234 种（变长画布），**全部样本长边 == 1024**（400/400）、短边最大 978——
  NWPU 非方图上 keep_ratio Resize 是**真实重缩放**（scale_factor 逐图确定，400 样本 389 个不同值），
  而非 WHU 方图场景的 no-op。该 resize 约定原/对齐两臂逐字相同（§3），单变量纪律不受影响；
  变长画布由 mmdet3 批内 pad（pad_size_divisor=64，继承自 model 配置，两臂相同）处理。
- **几何正确性（强制 prob=1，等价 rot180 期望）**：6 张真实图 bbox 最大误差 **0.000000 px**（6/6）；
  打包图像（PackDetInputs 后）与 rot180(无翻转图像) **逐位相等 True**；打包实例掩码 rot180 **IoU=1.0000**
  （inter=3992/union=3992）。掩码路径结论（源码核对）：mmdet3 RandomFlip._flip 直接翻 img/gt_bboxes/gt_masks/gt_seg_map
  （`results['gt_masks'].flip(...)`），PackDetInputs 仅打包不再翻转——两个链式 RandomFlip 各自直接翻转，
  不存在 mmdet2 的 'flip' 门控缺陷。
- val/test 路径：两 config 的 val 数据集均构建成功（CocoDataset 130 图），val[0] 输出逐位一致（(3,606,1024)）。

（方法论注：掩码 IoU 分母须用 `(m|exp).sum()` 计数；审核初版误用 `np.maximum(m|exp,1)`（逐元素取 max）导致
IoU 假性 ≈0，修正后 IoU=1.0000。最终报告数字均为修正后口径，掩码翻转经质心轨迹交叉验证。）

## 6. 仓内状态登记

- cb9fb67 提交 = 恰好 2 个新文件（原始 NWPU config 128 行入库 + augalign 21 行），工作树干净、无未跟踪文件——
  WHU 首审登记的「未跟踪 configs/nwpu/cat_mask_rcnn_r50_3x_nwpu.py」事项已随本提交解决。
- 自 WHU v2.0 复审对象 2de55a6 以来的中间提交 b4cd5e5（WHU augalign 注释刷新）经逐行核验为**纯注释改动**
  （1 文件 1+/5−，无非注释行为行），与本臂无关。

## 7. 问题分级汇总

| # | 级别 | 内容 | 处置建议 |
|---|---|---|---|
| 1 | 非阻断（注释口径） | 原始 config 头注释称 Resize(1024,1024) 为 "native-size protocol analogue"，但 NWPU 非方图上 keep_ratio 语义 = 长边缩至 1024 的真实重缩放（实测 234 种画布、长边恒 1024）——措辞与实测语义有出入；原 config 未动，两臂 resize 逐字相同，单变量纪律不受影响 | 论文/结果表引用时按"长边 1024 keep_ratio"口径表述 |
| 2 | 记录项 | 原三向翻转 mmcv 语义 = 单币 0.75 + 方向均匀（每方向边际 0.25），与任务描述"三向 0.75"口径差异为表述 shorthand（同 WHU §2.2 附注） | 无需动作（原 config 未动） |

阻断问题：**无**。深对比恰为预期 3 键（非管线键零差异，36ep/选模/数据注册逐键继承）、resize 逐字保留 +
三向→双向恰为预期、插件仓上下文注册表解析（site-packages mmdet3.3.0）+ 真实 NWPU 数据翻转实证（像素级 189/189 +
185/185、独立性 χ² 达标、bbox 0px、图像逐位、掩码 IoU 1.0）全部通过。

## 8. 主要证据索引（实测输出摘录）

- 深对比：`only_in_orig=[] only_in_align=[] differing=['train_dataloader.dataset.pipeline','train_pipeline','work_dir']`；
  train_cfg.max_epochs orig=36 align=36；save_best 'coco/segm_mAP' 两臂相同；model/param_scheduler/optim_wrapper/
  val_test_dataloader/evaluators/test_pipeline/metainfo/custom_imports equal=True（全列）。
- 管线：`identical=True`（Load×2/Resize/Pack）；`VERBATIM Resize preserved (dict equality): True`。
- 上下文：mmdet 3.3.0 自 `/data2/wangcheng/envs/cvt2/.../site-packages/mmdet/__init__.py`；sys.path 含 CATNet、无 mmdetection 仓；
  dataset = mmdet.datasets.coco.CocoDataset（520/130）。
- 掷币：h 0.4725 / v 0.4625 / χ²=2.323 / 像素核验 h 189/189、v 185/185。
- 画布：`all long edges == 1024: True`；234 distinct shapes；scale_factor 389 distinct。
- 几何：bbox max_err 0.000000px（6/6）；`packed img == rot180(noflip img): True`；`mask rot180 IoU: 1.0000 (3992/3992)`。
- git：HEAD cb9fb67（2 文件 149 行新增，工作树干净）；b4cd5e5 纯注释。

VERDICT: PASS
