# G1 独立审核报告：SOLOv2 增强对齐臂（AUGALIGN-WHU-20261118）

- 审核人：G1 独立子代理（AUGALIGN-WHU-20261118 家族，SOLOv2 臂）
- 日期：2026-11-18
- 预注册：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（v1.0 + v1.1/v1.2/v1.3 修订；本臂涉 C1-C6 与 §7 detectron2 条目）
- 被审仓库：`/home/wangcheng/project/AdelaiDet`，对齐状态 commit **90a38c5**（`90a38c57cfbc1b6e7c98e59f67d8ac3255735a6f`）
- 运行时环境：`/data2/wangcheng/envs/dt2`（detectron2 git checkout `/data2/wangcheng/detectron2-9eb4831`，`__version__` 0.1.3，实际 API 形态：`StandardAugInput`/`apply_augmentations` 新式入口 + `fvcore.transforms`）
- 审核独立性声明：本审核自行执行全部命令与实验，未参考家族内其他臂的既有报告。
- 验证脚本（不复入仓）：`/tmp/augalign_review_solov2/{cfg_diff,verify,verify3,verify4,verify5,verify6,provenance,debug1}.py`，均以 `python -I` 运行。

## 1. 审核范围

| 对象 | 路径 | 状态 |
|---|---|---|
| 原始 yaml | `configs/WHU/solov2_R50_1x_whu1024.yaml`（_base_ 链 `configs/SOLOv2/Base-SOLOv2.yaml`） | 90a38c5 入版 |
| 对齐 yaml | `configs/WHU/solov2_R50_1x_whu1024_augalign.yaml` | 90a38c5 新增 |
| mapper | `adet/data/augalign_dataset_mapper.py` | 90a38c5 新增 |
| 开关 | `adet/config/defaults.py:15`（`_C.INPUT.AUGALIGN = False`） | 90a38c5 增量 |
| 接线 | `tools/train_net.py:119-121`（`build_train_loader` elif 分支） | 90a38c5 增量 |
| 父类 mapper | `adet/data/dataset_mapper.py`（`DatasetMapperWithBasis`）+ `adet/data/detection_utils.py` fork | 既有 |
| 模型 GT 消费 | `adet/modeling/solov2/solov2.py` | 含未提交改动（§5 登记） |

原 run 事实核对：原 run 落盘 `log.txt` 首部命令行为
`config_file='configs/WHU/solov2_R50_1x_whu1024.yaml'` + `opts=['OUTPUT_DIR', .../solov2_R50_1x_whu1024_bs8lr05m]`（detectron2 标准 default_argument_parser，即 `tools/train_net.py` 入口；仓内另一入口 `tools/train_net_minimal.py` 为 CitySample protocol-B 专用，与 WHU 无关）。原 run 冻结 `config.yaml` 与被审原始 yaml 合并结果逐键一致（仅 yaml dump 的 list/tuple 序列化形态差，数值相同）——被审原始 yaml 即原 run 实跑配置。

原 run 增强配方（运行时实例化取证，见 §3.2）：
`[ResizeShortestEdge((640,672,704,736,768,800), max=1333, choice), RandomFlip()]`（AdelaiDet fork `build_augmentation`，`INPUT.HFLIP_TRAIN=True` 默认）＝ 预注册所述「ms 短边 640-800 choice + hflip0.5」。`MASK_FORMAT: bitmask`（Base-SOLOv2.yaml）。

## 2. 逐项检查结果

### 2.1 契约五元组语义等价（C1-C6）——独立复测

构造 `build_augalign_augmentations()`（dt2 环境），得到的增强列表与预注册 §7 detectron2 方案逐项一致：

```
RandomApply(ResizeShortestEdge([896,960,1024,1088,1152], max=1152, choice), prob=0.5)
ResizeShortestEdge([1024], 1024, choice)
RandomFlip(prob=0.5)                       # horizontal
RandomFlip(prob=0.5, horizontal=False, vertical=True)
```

3000 次合成试验（1024² 随机 uint8 图，`StandardAugInput.apply_augmentations`）：

| 契约 | 结果 | 判定 |
|---|---|---|
| C1 画布 1024² | 3000/3000 试验终态恰为 1024×1024（`RSE([1024],1024)` 对方图恒等精确；1024/896=8/7 等五档比例均为精确二进有理数，无舍入） | 通过 |
| C2 hflip | 频率 0.497 | 通过 |
| C3 vflip | 频率 0.512；h-v 联合表≈乘积（P(h,v)=0.247 vs 0.254 等），两枚独立骰子 | 通过 |
| C4 抖动 | 触发率 0.502；五档均匀 {896:324, 960:292, 1024:296, 1088:299, 1152:295}；坐标净误差 vs 解析式 1.14e-13（float eps 级，净恒等）；图像退化恰发生在「触发且档位≠1024」（1024 档 PIL 同尺寸 resize=逐位复制，实测 305 例像素级改变全部来自非 1024 档）＝插值退化语义 | 通过 |
| C5 禁用 | 对齐列表仅上述 4 项；原 ms640-800/CROP/IS_ROTATE 均不进入（`INPUT.CROP.ENABLED=False`、`INPUT.IS_ROTATE=False` 两臂同值；且子类整体替换 `self.augmentation`，即使误开 CROP 也会被替换掉） | 通过 |
| C6 顺序 | 抖动(RandomApply 第 1) → 回缩(RSE1024 第 2) → hflip(第 3) → vflip(第 4) | 通过 |

运行时源码取证（`/data2/wangcheng/detectron2-9eb4831` + `fvcore`）：
- `RandomApply.__init__(transform, prob)` 收单 transform（此 d2 版本签名），mapper 传单个 RSE——正确用法；
- `ResizeShortestEdge`：`np.random.choice` 档位、`max(newh,neww) > max_size` 才钳制（方图 1024→1152 恰不触界）、图像 `Image.BILINEAR`、坐标线性；
- `RandomFlip` 默认 horizontal prob=0.5（原 run hflip 同源）；`VFlipTransform.apply_coords: y→H−y`、图像 `np.flip`；
- `ResizeTransform.apply_segmentation` 强制 NEAREST（本臂标注为 polygon 路径，不经过；见 §2.3 登记）。

**登记的框架级偏差（非阻断，与 CondInst 臂共担）**：d2 系标注以 polygon 几何变换（`transform_instance_annotations` → `apply_polygons`，纯坐标），无 Ours 的掩码 NEAREST 往返量化；图像路径退化逐位同语义。mapper 文件头已登记该项，预注册 §7 的 d2 方案即按此实现口径书写。

### 2.2 单变量纪律（yaml 深对比）

dt2 环境以 adet `get_cfg()` 分别加载两 yaml（含 _base_ 链合并、freeze），展平 379 键逐键 diff：

```
N_KEYS 379, N_DIFF 2
DIFF INPUT.AUGALIGN: False -> True
DIFF OUTPUT_DIR: .../solov2/solov2_R50_1x_whu1024_bs8lr05m -> .../augalign/solov2/..._augalign
```

90k 步与调度不变：`MAX_ITER=90000`、`STEPS=(60000,80000)`、`BASE_LR=0.005`、`IMS_PER_BATCH=8`、`WARMUP_ITERS=1000`、`WARMUP_FACTOR=0.01`、`CHECKPOINT_PERIOD=5000`、`EVAL_PERIOD=5000` 全部 SAME。数据（`whu1024_train/val`、`FILTER_EMPTY_ANNOTATIONS=False`）、模型（`SOLOv2`、R-50.pkl、NUM_CLASSES=1）、dataloader（workers 8、aspect grouping）全部 SAME。

`INPUT.MIN_SIZE_TRAIN=(640..800)` 在对齐臂为惰性值：mapper 实例化实测（§2.3）对齐 mapper 的 `augmentation` 不含该 RSE（整体替换），不产生任何行为。

SOLOv2 输入尺寸约束：`build_backbone(cfg)` 实测 `size_divisibility=32`，1024 % 32 = 0（抖动中间档 896-1152 亦全部 %32=0，但中间态不进 backbone，终态恒 1024²）；`ImageList.from_tensors` 零 padding。通过。

### 2.3 运行时可达与 GT 消费

**(a) 注入可达**：`tools/train_net.py` 唯一 `Trainer(DefaultTrainer)` 的 `build_train_loader`：`elif cfg.INPUT.AUGALIGN: mapper = AugAlignDatasetMapper(cfg, True)` → `build_detection_train_loader(cfg, mapper=mapper)`。SOLOv2 与 CondInst 共用该 Trainer；原 run 日志证明入口为 train_net.py 系。`AUGALIGN` 键全仓仅 4 处消费（defaults 定义、mapper 文档、train_net elif、两个 augalign yaml），不泄漏进模型/评测路径。

**(b) 替换生效**：父类 `DatasetMapperWithBasis.__call__` L153 `transforms = aug_input.apply_augmentations(self.augmentation)` 消费实例属性；子类 `__init__` 在 super() 之后整体替换。运行时实例化对比：

```
ORIG  mapper.augmentation: [RSE((640..800),1333,choice), RandomFlip()]
ALIGN mapper.augmentation: [RandomApply(RSE([896..1152],1152,choice),0.5), RSE([1024],1024), RandomFlip(0.5), RandomFlip(0.5,v)]
两 mapper 除 augmentation 外全部实例属性（__dict__ 对比）零差异
```

**(c) SOLOv2 GT 消费（dense mask grid）**：WHU 标注为 COCO polygon list（train.json 143252 标注全为 list 型，图 1024²）。mapper 路径：d2 `transform_instance_annotations`（AdelaiDet fork 仅加 beziers 委托原版）对 polygon 做 `apply_polygons` 纯几何变换 → `annotations_to_instances(mask_format="bitmask")` 在**最终画布 1024² 上一次性栅格化**为 `BitMasks`。即 GT 恰是「精确变换后的多边形」的单次栅格化——与原 run 同一函数、同一代码路径（原 run 的 hflip 亦走 `apply_polygons`）；无二次重采样、无跨 epoch 误差累积。37 张真图端到端（30 随机 + 2 富标注 + 5 空）：输出 `image=(3,1024,1024)`、`gt_masks=BitMasks(N,1024,1024)`，`gt_boxes`（apply_box 线性恒等+clip）与栅格化多边形外接框一致（min IoU 0.611；恒等变换对照同一样本 min 0.633 —— 该松弛为 WHU 存档 bbox 与 polygon 本身不紧贴，数据集固有，非对齐引入）。

**(d) 翻转栅格化边界约定（定量登记）**：`rasterize(flip(poly))` vs `flip(rasterize(poly))` 非逐位相等（pycocotools 对整数坐标边界的包含约定不对称）：hflip 平均 IoU 0.997（13/24 逐位同）、vflip 0.971（min 0.833，最差 62 像素/0.006% 画布）；多边形坐标 +0.25 偏移后两者均升至 ≈0.995——根因确证为栅格化边界约定而非几何误差。监督使用的是前者（精确翻转多边形的合法栅格化），与原 run hflip 完全同类同机器；SOLOv2 训练时 GT 还要 `imrescale(1/output_stride)` 降到 mask 分支网格，边界 ±1px 影响进一步稀释。非阻断。

**(e) 空 GT 路径**：339 张零标注图（`FILTER_EMPTY_ANNOTATIONS=False`）经 mapper 产出无 `gt_masks` 字段的空 `Instances`（不崩溃，实测 5/5）；消费端由 solov2.py 未提交补丁 `per_im.has("gt_masks")` 空分支合成空 GT——该补丁在同一工作树上对原 run 与对齐 run 同等生效（原 run 90k 完训已行使此路径）。

### 2.4 vflip 合法性

WHU-1024 为星下点遥感影像，无方向先验，垂直翻转不改变 building 语义；vflip 为预注册 C3 预期对齐项（原 run 仅 hflip 属被替换的原配方）。与 CondInst 臂同款 RandomFlip(vertical=True) 实现，机器同源。判定：预期对齐项，无副作用。

### 2.5 dataloader 路径

两臂均走 `build_detection_train_loader(cfg, mapper=...)`（d2 build.py L299-）：dataset dicts（`filter_empty=False`，同一 2943 图）、`MapDataset(mapper)`、`TrainingSampler`、`ASPECT_RATIO_GROUPING=True`（两臂同键同值）。仓内无 batch_sampling/自定义 loader 代码（全仓 grep：mapper 构造点仅 train_net.py 三分支；`adet/` 无 loader 构建）。两臂图像均为正方形（原 640-800²、对齐恒 1024²），aspect ratio grouping 分桶退化同态。test loader 用 `DefaultTrainer` 默认（`build_detection_test_loader(cfg, dataset_name)`，d2 默认 mapper，`MIN_SIZE_TEST=800` 两臂同值）；选模=model_final 原机制，对齐 yaml 未引入任何选模/评测改动。判定：行为不变。

## 3. commit 状态与未提交改动登记（WHU campaign 遗留）

commit 90a38c5 本身为纯增量（defaults +2 行、`adet/data/__init__.py` 导入、新 mapper、4 个 yaml〔2 原始入版 + 2 对齐〕、train_net.py +4 行），无其他夹带。工作树遗留（同一树上两臂共享，不影响本臂等价性，建议 G3 全量发射前 commit）：

- `M adet/modeling/solov2/solov2.py`：空 GT 图合成空标签 + 全空 batch 掩码损失兜底（WHU 保留 339 空图协议所需；本臂依赖，见 §2.3(e)）
- `M adet/data/citysample_builtin.py`、`M adet/layers/csrc/ml_nms/ml_nms.cu`、`M adet/modeling/condinst/{dynamic_mask_head,mask_branch}.py`：CondInst/其他 campaign 遗留，SOLOv2 路径不涉及
- `?? adet/data/whu_builtin.py`（WHU 数据注册，经已提交的 `builtin.py:65` 导入）、`?? adet/data/nwpu_builtin.py`、`?? configs/NWPU/`：未跟踪遗留

## 4. 问题分级

**阻断项：无。**

非阻断建议/登记：
1. 【登记】d2 系 polygon 标注无掩码 NEAREST 往返退化（C4 掩码侧语义与 Ours 存在框架级偏差；坐标净恒等与图像退化语义一致；mapper 头注释已登记，家族级口径）。
2. 【登记】vflip 栅格化边界约定（平均 IoU 0.971 vs hflip 0.997，根因已证为 pycocotools 整数边界约定；与原 run hflip 同机器同类，监督无累积退化）。
3. 【登记】C1 解释口径：原 run 为 ms640-800（无固定画布），本臂按预注册 §7 d2 方案与「抖动定义在原生 1024 空间±12.5%」的联合逻辑取 1024² 画布（与 CondInst 臂一致）；实际生效训练分辨率由 640-800² 升至 1024²，属替换 ms 增强的预期后果，G2 smoke 时注意显存。
4. 【建议】`whu_builtin.py` docstring 写「150 张无标注」与实际 339 张不符（yaml 注释 339 为准），随遗留改动一并修正。
5. 【建议】§3 所列未提交改动在 G3 全量发射前入版（尤其 solov2.py 空 GT 补丁——本臂正确性依赖它，虽两臂共享）。

## 5. 结论

对齐 yaml 相对原始 yaml 恰为 {INPUT.AUGALIGN, OUTPUT_DIR} 两键之差（379 键运行时深对比）；增强实现与预注册 A 系五元组逐项等价（合成分布 3000 次复测全指标达标）；mapper 注入在 SOLOv2 训练路径可达且除增强列表外零状态差异；GT（dense mask grid）经纯几何 polygon 变换后在 1024 画布单次栅格化，无退化路径，与原版机器一致；size_divisibility、dataloader、选模机制行为均不变；vflip 为预期对齐项。未发现阻断问题；框架级偏差与遗留改动已登记。

VERDICT: PASS

## v2.0 复审记录

- 复审人：v2.0 契约变更复审子代理（detectron2 系三臂，独立执行全部验证，不采信实现者自述）
- 日期：2026-11-18
- 依据：预注册 v2.0 修订段（`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` "# v2.0 契约修订"——用户决策关闭对比算法多尺度增强；C4' = 抖动整项移除，d2 系条目"mapper 增强列表删 RandomApply[ResizeShortestEdge 五档]，保留回缩+双翻转"；C1/C2/C3/C5/C6 不变）。v1.x G1 中 C4 部分作废重审，其余条款与运行时可达结论沿用复核。
- 被审提交：AdelaiDet **61e3c55**（HEAD，`git log` 实证；本臂与 CondInst 共仓共用 mapper，但按臂独立验证）。复审脚本 `/tmp/augalign_v2_review/{cfgdiff_adet,dist_dt2,inject_dt2}.py`（dt2 环境，被审仓库零修改）。

### 1. v1.x→v2.0 提交审查（git diff）

- `git show 61e3c55`：恰 1 文件 `adet/data/augalign_dataset_mapper.py`，+1/−9——删 `AUGALIGN_JITTER_SCALES` 常量与 `T.RandomApply(T.ResizeShortestEdge(五档,1152,choice), 0.5)` 整项，注释更新为 v2.0 说明。**改动恰为抖动移除，无夹带。** ✔
- 区间 `git diff 90a38c5..61e3c55`：仅该 1 文件、无中间 commit；`configs/WHU/solov2_*.yaml`、`adet/config/defaults.py`、`tools/train_net.py`、`adet/data/__init__.py` 零改动。工作树遗留（本臂相关的 `M adet/modeling/solov2/solov2.py` 空 GT 补丁及其余 M/未跟踪文件）与 v1.x G1 §3 登记完全一致，无新增——空 GT 合成路径依赖（v1.x §2.3(e)）在 v2.0 下继续生效。✔
- 代码级 grep：`AUGALIGN_JITTER_SCALES` 与代码内 `RandomApply` 零命中（仅模块 docstring L8 残留 v1.x 契约描述文字，惰性，见登记 S1）。✔

### 2. yaml 深对比（dt2 环境，adet get_cfg）

重跑 v1.x 同款深对比：展平 **379 键**，差异**恰为** `INPUT.AUGALIGN`（False→True）与 `OUTPUT_DIR`——与 v1.x G1 §2.2 完全一致。抽查 `MAX_ITER=90000`、`STEPS=(60000,80000)`、`BASE_LR=0.005`、`IMS_PER_BATCH=8`、`EVAL_PERIOD=CHECKPOINT_PERIOD=5000`、`FILTER_EMPTY_ANNOTATIONS=False`、`MIN_SIZE_TEST=800`、`CROP.ENABLED=False`、`IS_ROTATE=False` 两臂同值；选模=model_final 原机制无改动。✔

### 3. v2.0 增强列表语义（三件套）

`build_augalign_augmentations()`（dt2 环境，本臂直接复用同一函数）实际构建恰 3 项：

```
[ResizeShortestEdge(short_edge_length=[1024], max_size=1024, sample_style='choice'),
 RandomFlip(prob=0.5, horizontal=True,  vertical=False),
 RandomFlip(prob=0.5, horizontal=False, vertical=True)]
```

- **C1 画布=原生**：1024² 方图上 RSE([1024],1024) 恒等缩放——单独实证 ResizeTransform(new_h=new_w=1024)、图像逐位恒等（PIL 同尺寸 resize=精确复制）。终态恒 1024²，`size_divisibility=32` 整除、零 padding（v1.x §2.2 论证沿用）。✔
- **C2/C3 双翻转独立**：两枚独立实例、各自 `_rand_range()`（v1.x §2.1 机制证明沿用；区间 diff 证明翻转项逐字未动）；分布复测见 §4。✔
- **C5 净**：原 ms640-800+hflip 经 `self.augmentation` 整体替换不进入；`INPUT.MIN_SIZE_TRAIN=(640..800)` 对齐臂仍为惰性值。✔
- **C6 顺序**：画布→hflip→vflip。✔
- **C4' 残留不对称**：Ours 含 ±12.5% 重采样退化抖动 vs 本臂无——预注册诚实条款登记（仅插值退化、无坐标效应、方向对 Ours 略有利），非违约。✔
- **SOLOv2 特查沿用**：GT 消费（polygon 纯几何变换 → 1024 画布单次栅格化 bitmask）与翻转栅格化边界约定（v1.x §2.3(c)(d)）不受抖动移除影响——移除抖动只会让 polygon 变换链更短（仅画布恒等+翻转），栅格化行为与 v1.x 的"未触发抖动"子集完全同型。✔

### 4. 合成分布抽验（dt2，旧式 `apply_transform_gens`，N=4000，seed 20261118）

- 画布：4000/4000 恒 1024×1024。✔
- 四翻转态 (h,v)：(0,0)=948 / (1,0)=1003 / (0,1)=1028 / (1,1)=1021 → **P = 0.2370 / 0.2507 / 0.2570 / 0.2552，各≈0.25**；边际 hflip=0.5060 / vflip=0.5122；χ²(3df)=0.999 < 7.815@0.05（独立）。✔
- 无翻转态 948/948 输出与输入逐位一致（v2.0 无非恒等图像路径）；h/v/hv 态与 numpy 对应翻转逐位相等。✔
- 交叉印证：与 CondInst/MaskDINO 臂同 seed 同数值（三栈 RNG 消费序一致：np.random.choice 单元素档 + 两枚 _rand_range），独立复测互相印证。✔

### 5. 注入路径与 is_train=False（未受 v2.0 影响）

- 区间 diff 证明 `tools/train_net.py` 的 `elif cfg.INPUT.AUGALIGN` 分支与 `defaults.py` 键注册逐字未动；`AUGALIGN` 键全仓消费点不变（无泄漏进模型/评测路径，v1.x §2.3(a) 沿用）。✔
- 实例化实证：`AugAlignDatasetMapper(solov2_aligned_cfg, True).augmentation` = 三件套（3 项，无 RandomApply）；除增强列表外 mapper 实例属性与原版同一继承结构。✔
- `is_train=False`：以 False 构造时 eval 增强 = `RSE((800,800), max 1333)`，与原始臂 eval mapper 逐项相同（实证 True）——test 路径（DefaultTrainer 默认 loader + d2 默认 DatasetMapper）与 v1.x §2.5 完全一致，v2.0 零影响。✔

### 6. 非阻断登记

- **S1(v2.0)（文档陈旧）**：mapper 模块 docstring L8-11 与 `solov2_R50_1x_whu1024_augalign.yaml` 头注释仍描述 v1.x C4 五档抖动（惰性文本，无行为效应；函数内注释已标 v2.0）。建议随下次提交刷新。
- **S2(v2.0)**：Ours vs 对齐臂的重采样不对称按预注册诚实条款执行与表述。
- v1.x G1 的建议 4/5（whu_builtin docstring 数字、遗留改动 G3 前入版）继续有效；G2 smoke 须按 v2.0 重发。

### 7. v2.0 判定

v2.0 提交恰为抖动移除（+1/−9 单文件、区间无夹带、翻转/画布项未动）；三件套语义符合 v2.0 契约（RSE 恒等画布=原生 1024、双翻转独立、C5 净、C6 顺序对）；379 键深对比仍恰为 {INPUT.AUGALIGN, OUTPUT_DIR}；dt2 合成分布四态≈0.25、画布恒 1024、无翻转路径逐位无操作；注入/eval/test 路径与 SOLOv2 GT 消费机制逐字未动。未发现阻断级问题。

VERDICT(v2.0): PASS
