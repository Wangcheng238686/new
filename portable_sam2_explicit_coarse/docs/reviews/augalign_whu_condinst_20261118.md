# G1 独立审核报告：CondInst 增强对齐臂（AUGALIGN-WHU-20261118）

- 审核人：G1 独立审核子代理（AUGALIGN-WHU-20261118 家族，与实现者无关，独立执行全部验证）
- 日期：2026-11-18
- 预注册：`/home/wangcheng/project/new/portable_sam2_explicit_coarse/docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（v1.1/v1.2/v1.3 修订段均已读，契约 C1–C6 逐条核对）
- 被审仓库：`/home/wangcheng/project/AdelaiDet` @ **commit 90a38c5**（`git log` 确认 HEAD=90a38c5，对齐状态即该 commit）
- 待审文件（均为 90a38c5 提交内容，`git show --stat 90a38c5` 核对共 8 文件，本臂涉及其中 6 个）：
  - 原始：`configs/WHU/condinst_MS_R_50_1x_whu1024.yaml`（`_BASE_` 链 → `configs/CondInst/Base-CondInst.yaml`）
  - 对齐：`configs/WHU/condinst_MS_R_50_1x_whu1024_augalign.yaml`（新增）
  - mapper：`adet/data/augalign_dataset_mapper.py`（新增）
  - 接线：`adet/config/defaults.py`（+`_C.INPUT.AUGALIGN = False`）、`adet/data/__init__.py`（+import）、`tools/train_net.py`（+elif 分支）
- 环境：`/data2/wangcheng/envs/dt2/bin/python`（python 3.9），detectron2 0.1.3 导入自 **/data2/wangcheng/detectron2-9eb4831 本体**（实证 `detectron2.__file__`），fvcore 0.1.x 自 site-packages
- 审核方式：源码级审查（d2 9eb4831 实际源码）+ get_cfg 全键深对比 + mapper 真实构建路径实证 + 独立合成样本分布复测（N=3000，seed 20261118，旧式 `apply_transform_gens(augs, img)` API，未采信实现者数据）
- 审计脚本：`/tmp/augalign_audit_g1/test_semantics.py`、`/tmp/augalign_audit_g1/test_config.py`（被审仓库零修改，仅读）

## 1. 审核范围

逐项核对：语义等价（C1–C6）、单变量纪律（全键 diff）、运行时可达（键注册/elif 分支/mapper 构建链/eval 路径）、d2 特查（polygon 几何级联偏差、CROP/IS_ROTATE 不进入、RandomApply 单 transform API 约束、max_size 边界、插值核实现）、独立合成分布复测。不修改任何被审仓库文件。

## 2. 逐项检查结果

### 2.1 语义等价（契约 C1–C6）

对齐增强列表（`build_augalign_augmentations()` 实际构建输出，非纸面推断）：

```
[RandomApply(ResizeShortestEdge([896,960,1024,1088,1152], max_size=1152, choice), prob=0.5),
 ResizeShortestEdge([1024], max_size=1024, choice),
 RandomFlip(prob=0.5, horizontal=True,  vertical=False),
 RandomFlip(prob=0.5, horizontal=False, vertical=True)]
```

**C4 抖动门控与抽档（源码 + 实证）**
- `RandomApply`（d2 9eb4831 `data/transforms/augmentation_impl.py` L36–69）：`do = self._rand_range() < self.prob`（`np.random.uniform(0,1)`），未触发返回 `NoOpTransform()`（精确无操作）；触发时委托内部 transform 的 `get_transform`。
- **本构建 API 约束实证**：`T.RandomApply([<RSE>], prob=0.5)` 抛 `AssertionError: The given transform must either be a Transform or Augmentation instance. Not <class 'list'>`——该 0.1.3 构建的 RandomApply **只收单个 transform 实例**；mapper 传单个 `T.ResizeShortestEdge(...)` 是此约束下的唯一正确写法，实现注释属实。✔
- `ResizeShortestEdge.get_transform`（同文件 L149–170）：choice 采样 `np.random.choice(short_edge_length)` 五档均匀；方图 1024² 上 `scale = size/1024`，`newh=neww=size` 精确整数；钳制条件为 `max(newh,neww) > self.max_size`（**严格大于**），s=1152 档 `max=1152 > 1152` 为 False → 不钳制（实证：3000 次采样中 1152 档出现 295 次，且每次回缩段输入尺寸=1152，`rescale 段恒消费抖动输出并回 1024` 实证 True）。mapper 注释"max_size 1152 不钳制方图"正确。✔
- **两段级联净坐标恒等（逐档实证，2000 个随机顶点含非整数坐标）**：

| s 档 | 净尺度比 | 坐标最大误差 | 图像退化（mean abs diff / 变化像素占比 / 逐位恒等）|
|---|---|---|---|
| 896 | 1.00000000000000000 | 1.137e-13 px | 23.76 / 97.88% / 否 |
| 960 | 1.00000000000000000 | 1.137e-13 px | 21.71 / 97.49% / 否 |
| 1024 | 1.00000000000000000 | 0（精确） | 0 / 0 / **是** |
| 1088 | 1.00000000000000000 | 1.137e-13 px | 19.69 / 97.22% / 否 |
| 1152 | 1.00000000000000000 | 1.137e-13 px | 19.78 / 97.36% / 否 |

  坐标误差 ≤1.14e-13 px 为纯 IEEE 双精度舍入（pycocotools 栅格化前不取整，量级低于栅格化精度 6 个数量级以上）；图像路径 s≠1024 档退化为真（双线性重采样往返）；s=1024 档 PIL 同尺寸 resize **逐位恒等**（正面发现：触发且抽中 1024 档 ≈ 无操作，与 Ours 的 1024 档语义一致）。✔
- `ResizeTransform.apply_coords`（9eb4831 `data/transforms/transform.py` L115–118）：坐标按 `new/old` 浮点线性缩放；框经 `apply_box` 同一线性级联——框线性口径成立。✔

**C2/C3 翻转独立掷币（源码 + 实证）**
- `AugInput.apply_augmentations`（9eb4831 `data/transforms/augmentation.py` L218–238）：按列表顺序**逐个** aug 调用 `aug.get_transform(...)`，每个 Augmentation 实例各自掷币（RandomApply 的 `_rand_range`、每个 RandomFlip 自己的 `_rand_range`、RSE 的 `np.random.choice`），无共享门控状态。两个 `RandomFlip` 为独立实例（实证 `f_h is not f_v`），参数 h-only / v-only、各 prob=0.5（实证断言通过）。`RandomFlip.get_transform`（impl L92–102）触发返回 `HFlipTransform(w)`/`VFlipTransform(h)`（fvcore np.flip，精确无损），未触发 NoOp。✔
- 实证（N=3000）：hflip 边际 0.4967、vflip 边际 0.5117；2×2 联立 (no/no, yes/no, no/yes, yes/yes) = (717, 748, 793, 742)；独立性 χ²(3df)=2.217 < 7.815@α=0.05 → 与独立一致。✔

**C1 画布**：原 run 输入分辨率 = 1024 档（原 run 训练增强 RSE 短边 640–800 对 1024 方图放大；MIN_SIZE_TEST=800/max1333 仅 eval）。对齐管线无条件 `ResizeShortestEdge([1024], 1024)` 恒回 1024²（实证 3000/3000 输出 1024×1024×3，回缩段 3000/3000 映射到 1024 且消费抖动段输出）。✔

**C5 禁用清单**：对齐增强列表仅 4 元组（门控抖动/回缩/双翻转），无光度 HSV、裁剪、mosaic、mixup、copy-paste、erasing、旋转/平移/剪切/透视、BGR、autoaugment。AdelaiDet 原 ms 640–800 + hflip 经 mapper 整体替换不进入；CROP/IS_ROTATE 见 2.4。✔

**C6 顺序**：列表序 = 抖动 → 回缩画布 → hflip → vflip（`apply_augmentations` 按序执行，实证每次采样的 transform 序列前两位恒为 [jitter-or-NoOp, ResizeTransform(→1024)]）；与 Ours 实现（whu_instance_dataset.py@20505d8 L327–356）同序。✔

**未触发分支零退化**：实证 1494/1494 次未触发抖动的样本，撤销翻转后与原图**逐位一致**（NoOp + 回缩段 1024→1024 PIL 同尺寸 resize 逐位无损）——门控关闭时无任何隐藏图像操作。✔

### 2.2 单变量纪律（全键深对比）

`adet.config.get_cfg()` + `merge_from_file` 载入两 yaml（两文件均 merge 成功），递归展平 **379 个键**逐键深对比：
- 差异键**恰为** `INPUT.AUGALIGN`（False→True）与 `OUTPUT_DIR`（augalign 专用新目录）——均在允许集内，无第三变量。✔
- 关键运行键逐键一致（实证打印）：`SOLVER.MAX_ITER=90000`、`STEPS=(60000,80000)`、`IMS_PER_BATCH=8`、`BASE_LR=0.005`、`CHECKPOINT_PERIOD=5000`、`TEST.EVAL_PERIOD=5000`、`MODEL.WEIGHTS=R-50.pkl`、`META_ARCHITECTURE=CondInst`、`FCOS.NUM_CLASSES=1`、`CONDINST.MAX_PROPOSALS=500`、`DATASETS.TRAIN=("whu1024_train",)`、`DATASETS.TEST=("whu1024_val",)`、`NUM_WORKERS=8`、`FILTER_EMPTY_ANNOTATIONS=False`、`VERSION=2`。选模/评测机制（d2 原生 EVAL_PERIOD val 评测 + 日志解析 best，无 save_best 配置项可改）原样继承。✔
- `INPUT.MIN_SIZE_TRAIN=(640,...,800)` 两配置同值残留（继承 Base-CondInst.yaml）：对齐臂运行时被 mapper 整体替换**不消费**，键值层面不构成第二变量；原臂消费——两臂的运行时行为差异全部来自增强替换本身，符合"唯一变量=训练增强"。✔

### 2.3 运行时可达

- **键注册**：`adet/config/defaults.py` L14–15 `_C.INPUT.AUGALIGN = False`（继承 detectron2 defaults `_C` 基座再叠加）；实证两 yaml merge_from_file 无报错（若未注册则 Non-existent key 报错）。✔
- **elif 分支**（tools/train_net.py L117–123）：`if cfg.MODEL.FCPOSE_ON: FCPoseDatasetMapper` → `elif cfg.INPUT.AUGALIGN: AugAlignDatasetMapper` → `else: DatasetMapperWithBasis`。实证 `MODEL.FCPOSE_ON=False`（defaults L345，两 yaml 均不设）→ AUGALIGN 分支可达；CondInst 无 FCPose 语义，优先级排序安全。✔
- **默认路径不漂移**：merge 原始 yaml 后 `INPUT.AUGALIGN=False`，实证 `DatasetMapperWithBasis(orig_cfg, True).augmentation = [ResizeShortestEdge((640,672,704,736,768,800), max_size=1333, choice), RandomFlip()]`——与原 run 增强（多尺度短边 640–800 choice + hflip 0.5，`adet/data/detection_utils.py:build_augmentation` L71–101 读源码确认）逐位一致。`build_train_loader` 是唯一入口改动，`build_test_loader` 未重写（d2 DefaultTrainer L451 默认 → d2 原生 DatasetMapper，与 AUGALIGN 无关）。✔
- **替换点正确性**：`AugAlignDatasetMapper.__init__` 先 `super().__init__(cfg, is_train)`（d2 DatasetMapper.__init__ 建 d2 原生增强 → DatasetMapperWithBasis L64 重建 adet 增强）再 `self.augmentation = build_augalign_augmentations()`。实证 `DatasetMapperWithBasis.__call__` L153 消费的属性名正是 `self.augmentation`（`aug_input.apply_augmentations(self.augmentation)`）；`AugAlignDatasetMapper(aligned_cfg, True).augmentation` 实际构建为 4 元组（类型序列断言通过）。is_train=False 时不替换，实证 eval 增强 = `RSE((800,800), max 1333)`，与原版 eval mapper 完全相同。✔

### 2.4 d2 特查

- **CROP 不进入**：`INPUT.CROP.ENABLED=False`（detectron2 默认，配置深对比实证两 yaml 同值）；DatasetMapperWithBasis L67 的 crop 插入分支不触发。双保险：即便 CROP 误开，插入发生在 super() 内部、早于子类整体替换，crop 也会被覆盖掉。✔
- **IS_ROTATE 不进入**：`INPUT.IS_ROTATE=False`（adet defaults L13，两 yaml 不设）；`DatasetMapperWithBasis.__call__` L104–111 的 `augmentation[0]/[1]` 索引分支（会对增强列表结构做假定）不触发，对齐 4 元组不被重排。✔
- **polygon 几何级联（框架级偏差，确认登记）**：d2 9eb4831 `detection_utils.transform_instance_annotations` L283–291 对 polygon 标注走 `transforms.apply_polygons`（内部 `apply_coords` 线性级联，L252–275 docstring 明示），bbox 走 `apply_box`+clip（坐标净恒等下 clip 无副作用）。**掩码通道无 NEAREST 往返量化**（标注全程为浮点 polygon，仅在最终 1024 画布栅格化一次）——相对 Ours（掩码 INTER_NEAREST 往返，边界量化在场）为框架结构性偏差，方向=对齐臂掩码 GT 略干净。该偏差已在 `augalign_dataset_mapper.py` docstring L15–16 登记（"已知框架级偏差(登记, 复核确认)"）；坐标通道净恒等已实证（2.1 表，≤1.14e-13 px），**不引入额外误差源**。注：预注册正文 C4 的"掩码 NEAREST"是 Ours 规格描述、§7 d2 条目未逐字登记此偏差（见 §4 建议 S1）。✔（偏差确认，登记位置为实现 docstring）
- **插值核实现差异（登记）**：d2 0.1.3 `ResizeTransform.apply_image` 对 uint8 走 **PIL `Image.BILINEAR`**（transform.py L92–96），而 Ours 用 cv2 INTER_LINEAR。同为双线性语义（预注册 §7 d2 条目的规格原语即 `ResizeShortestEdge`，其默认 interp 即 PIL BILINEAR），核实现差异（定点/边界处理）属框架结构差异，非违约（见 §4 建议 S2）。
- **AugList 独立掷币**：见 2.1 C2/C3（源码 L218–238 + χ² 实证）。✔

### 2.5 独立合成分布复测（dt2 环境，旧式 API）

`apply_transform_gens(augs, img)`（d2 旧式入口，augmentation.py `__all__` 导出）作用于合成 1024² 高频纹理 uint8 图，N=3000，seed=20261118：
- 输出尺寸 3000/3000 恒 1024×1024×3；回缩段 3000/3000 映射回 1024 且输入=抖动段输出。✔
- 触发率 **1506/3000 = 0.5020**；五档直方图 896:324 / 960:292 / 1024:296 / 1088:299 / 1152:295（触发内期望 ~301/档，均匀）。✔
- 净恒等分数（未触发 + 1024 档）= (1494+296)/3000 = **0.5967**（理论 0.6）。✔
- 抖动触发样本撤销翻转后图像 mean|diff|=17.10 > 0（退化为真）；未触发样本 1494/1494 逐位恒等。✔
- 交叉印证：与家族 Mask R-CNN 臂 G1 报告（同 seed 20261118）的触发率 0.5020、净恒等 0.5967 完全一致——两框架门控/档位采样消费同一 np.random 流前缀，独立复测互相印证；h/v 边际因各框架 RNG 消费顺序不同而不同（本臂 0.4967/0.5117），符合预期。✔

## 3. 仓库状态登记（非本臂对齐改动）

- HEAD=90a38c5；本臂对齐改动 = 8 文件提交（见头部），与任务描述一致。
- 未提交历史改动（WHU campaign 遗留，登记不属本次对齐）：`adet/modeling/condinst/dynamic_mask_head.py`、`adet/modeling/condinst/mask_branch.py`、`adet/modeling/solov2/solov2.py`、`adet/data/citysample_builtin.py`、`adet/layers/csrc/ml_nms/ml_nms.cu`（任务描述已预告的 5 个 M 文件全部在场，无新增 M 文件）。
- 另有未跟踪：`adet/data/nwpu_builtin.py`、`adet/data/whu_builtin.py`、`configs/NWPU/`。其中 `whu_builtin.py`（注册 whu1024_train/val/test）被 **90a38c5 已提交的** `adet/data/builtin.py` L65 import——即从该 commit 单独 checkout 无法运行，须连同未跟踪文件才可复现（历史状态，原 run 与对齐 run 同样依赖，不影响单变量纪律；建议 G3 前 commit，见 S3）。
- 原 run OUTPUT_DIR 存在（`.../condinst/condinst_MS_R_50_1x_whu1024_bs8lr05m`），对齐 OUTPUT_DIR 尚不存在——G1 先于 G2 smoke，状态正常。

## 4. 问题分级

**阻断级：无。**

**非阻断建议：**
- **S1（登记补全）**：polygon 无掩码 NEAREST 往返这一框架级偏差，已登记于 `augalign_dataset_mapper.py` docstring，但预注册正文（§7 d2 条目）无逐字条目（C4"掩码 NEAREST"仅为 Ours 侧规格描述）。建议在预注册追加一条 errata（覆盖 d2 三臂 CondInst/SOLOv2/MaskDINO，与 YOLO v1.3 修订的"框架结构差异登记"同格式）。语义影响：仅掩码通道重采样退化缺失（家族 Mask R-CNN 臂实测该退化对二值掩码 48.9% 样本非零、幅度有限），坐标与图像通道逐位对齐。
- **S2（登记）**：图像插值核为 PIL BILINEAR（d2 0.1.3 uint8 路径）vs Ours cv2 INTER_LINEAR——双线性语义一致、核实现有框架差异，建议随 S1 一并 errata 登记。
- **S3（可复现性）**：90a38c5 的 builtin.py 引用未跟踪的 whu_builtin.py/nwpu_builtin.py；建议 G3 发射前将 WHU/NWPU 遗留（含 5 个 M 文件）统一 commit + tag。
- **S4（G2 提示）**：对齐臂替换增强后无 "Augmentations used in training" 等价日志（原版 build_augmentation 才打印）；G2 smoke 时建议以 mapper 对象 dump（本报告 2.3 已给构建实证）或增强样本落盘作为触发证据。

## 5. 结论

对齐实现精确构成 A 系五元组：C4 门控 0.5 × 五档均匀抖动 + 无条件回缩 1024 画布（净坐标恒等 ≤1.14e-13 px、净尺度比精确 1.0、图像双线性往返退化为真、s=1024 与未触发分支逐位无操作）、C2/C3 独立 0.5 翻转（χ² 独立性通过）、C1 画布 1024 档、C5 禁用清单全净、C6 顺序同 Ours；379 键深对比差异恰为 {INPUT.AUGALIGN, OUTPUT_DIR}；键注册/elif 分支/mapper 替换点/eval 路径全部运行时可达且默认路径不漂移；RandomApply 单 transform API 约束、max_size=1152 边界、CROP/IS_ROTATE 旁路均已实证排除。唯一实质偏差（polygon 无 NEAREST、PIL 核）为框架结构性且已登记，不引入额外误差源。未发现阻断级问题。

VERDICT: PASS

## v2.0 复审记录

- 复审人：v2.0 契约变更复审子代理（detectron2 系三臂，独立执行全部验证）
- 日期：2026-11-18
- 依据：预注册 v2.0 修订段（`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` "# v2.0 契约修订"——用户决策"关闭这些对比算法的多尺度增强"，C4' = 抖动整项移除，C1/C2/C3/C5/C6 不变，残留不对称按诚实条款登记）。本臂 v1.x G1 结论中 C1/C2/C3/C5/C6 及运行时可达部分沿用复核，C4 部分作废重审。
- 被审提交：AdelaiDet **61e3c55**（HEAD，`git log` 实证）；复审脚本 `/tmp/augalign_v2_review/{cfgdiff_adet,dist_dt2,inject_dt2}.py`（dt2 环境逐臂运行，被审仓库零修改）。

### 1. v1.x→v2.0 提交审查（git diff）

- `git show 61e3c55`：恰 1 文件 `adet/data/augalign_dataset_mapper.py`，+1/−9——删 `AUGALIGN_JITTER_SCALES = [896,960,1024,1088,1152]` 常量与 `T.RandomApply(T.ResizeShortestEdge(...), prob=0.5)` 整项，函数内注释改为 v2.0 说明。**改动恰为抖动移除，无夹带。** ✔
- 区间 `git diff 90a38c5..61e3c55`：仅上述 1 文件（中间无其他 commit）；`configs/`、`adet/config/defaults.py`、`tools/train_net.py`、`adet/data/__init__.py` 零改动。工作树遗留（5 个 M 文件 + whu/nwpu 未跟踪）与本报告 §3 G1 登记完全一致，无新增。✔
- 代码级残留 grep：`AUGALIGN_JITTER_SCALES` 与代码内 `RandomApply` 用法零命中（仅模块 docstring L8 的 v1.x 契约描述文字残留，见登记 S1）。✔

### 2. yaml 深对比（dt2 环境，adet get_cfg）

重跑 v1.x G1 同款全键深对比：`get_cfg()+merge_from_file` 两 yaml，展平 **379 键**，差异**恰为** `INPUT.AUGALIGN`（False→True）与 `OUTPUT_DIR`（augalign 新目录）——与 v1.x G1 完全一致（v2.0 未触碰任何 yaml/配置键）。抽查运行键 `MAX_ITER=90000`、`STEPS=(60000,80000)`、`BASE_LR=0.005`、`IMS_PER_BATCH=8`、`EVAL_PERIOD=CHECKPOINT_PERIOD=5000`、`INPUT.CROP.ENABLED=False`、`INPUT.IS_ROTATE=False`、`MIN_SIZE_TEST=800` 两臂同值。✔

### 3. v2.0 增强列表语义（三件套）

`build_augalign_augmentations()` 实际构建（dt2 环境实证，非纸面）：

```
[ResizeShortestEdge(short_edge_length=[1024], max_size=1024, sample_style='choice'),
 RandomFlip(prob=0.5, horizontal=True,  vertical=False),
 RandomFlip(prob=0.5, horizontal=False, vertical=True)]
```

恰 3 项、无 RandomApply；结构断言（类型/参数/两枚翻转独立实例 `is not`/prob 各 0.5）全部通过。逐条款：
- **C1 画布**：1024² 方图上 `RSE([1024],1024)` 为恒等缩放——单独实证输出 ResizeTransform(new_h=new_w=1024)、图像**逐位恒等**（PIL 同尺寸 resize=精确复制；v1.x G1 §2.1 已证该性质，v2.0 直接继承为管线首段）→ 画布=原生，非"缩去缩回"。✔
- **C2/C3 翻转独立**：两枚独立 RandomFlip 实例、各自 `_rand_range()` 掷币（v1.x G1 §2.1 机制证明沿用，未受 v2.0 改动影响——区间 diff 证明翻转项未动）；本次复测独立性见 §4。✔
- **C5 禁用清单**：列表仅画布+双翻转，无任何光度/裁剪/mosaic 等；AdelaiDet 原 ms640-800+hflip 仍经 mapper 整体替换不进入。✔
- **C6 顺序**：画布→hflip→vflip（v2.0 预注册规格"顺序不变（画布→hflip→vflip）"）。✔
- **C4' 残留不对称**：本臂无重采样退化 vs Ours 有——预注册 v2.0"诚实条款"明确登记（方向对 Ours 略有利、仅插值退化无坐标效应），非违约。✔

### 4. 合成分布抽验（dt2，旧式 `apply_transform_gens`，N=4000，seed 20261118）

- 画布：4000/4000 恒 1024×1024。✔
- 四翻转态 (h,v)：(0,0)=948 / (1,0)=1003 / (0,1)=1028 / (1,1)=1021 → **P = 0.2370 / 0.2507 / 0.2570 / 0.2552，各≈0.25**（n=4000 二项 se≈0.0068，最大偏离 −1.9σ）。✔
- 边际 hflip=0.5060、vflip=0.5122；独立性 χ²(3df)=0.999 < 7.815@α=0.05。✔
- 无翻转态 948/948 输出与输入**逐位一致**（RSE 恒等段逐位无损，v2.0 无隐藏图像操作——比 v1.x 更强：无抖动即无非恒等路径）；h/v/hv 态输出与 numpy 对应翻转**逐位相等**（翻转精确无损）。✔
- 交叉印证：与 SOLOv2/MaskDINO 臂 v2.0 复测同 seed 同数值——三栈（d2 0.1.3 旧式 API、d2 0.6 AugInput 式）对此三件套 RNG 消费序一致（np.random.choice 单元素档 + 两枚 _rand_range），互相印证。✔

### 5. 注入路径与 is_train=False（未受 v2.0 影响）

- 区间 diff 证明 `tools/train_net.py` 的 `elif cfg.INPUT.AUGALIGN` 分支与 `adet/config/defaults.py` 的 `_C.INPUT.AUGALIGN = False` 逐字未动；`MODEL.FCPOSE_ON` 优先级排布不变（本臂 False，AUGALIGN 分支可达，v1.x §2.3 沿用）。✔
- 实例化实证：`AugAlignDatasetMapper(aligned_cfg, True).augmentation` = 上述三件套（3 项，无 RandomApply）。✔
- `is_train=False`：mapper 以 False 构造时 eval 增强 = `RSE((800,800), max 1333)`，与原始臂 `DatasetMapperWithBasis(orig_cfg, False)` 逐项相同（实证 True）——eval 路径与 v1.x G1 §2.3 完全一致，v2.0 零影响。✔

### 6. 非阻断登记

- **S1(v2.0)（文档陈旧）**：mapper 模块 docstring L8-11 与两个 augalign yaml 头注释仍描述 v1.x C4 五档抖动语义（惰性文本，无行为效应；函数内注释已正确标 v2.0）。建议下次提交时同步刷新为 C4' 口径。
- **S2(v2.0)（预注册条款复述）**：Ours 含重采样抖动 vs 对齐臂无——预注册诚实条款已登记，论文表述口径按该条款执行。
- v1.x G1 的 S3/S4（遗留改动入版、G2 触发证据方式）在 v2.0 下继续有效；G2 smoke 须按 v2.0 重发（旧契约 smoke 已作废）。

### 7. v2.0 判定

v2.0 提交恰为抖动移除（+1/−9 单文件、区间无夹带）；三件套语义逐条款符合 v2.0 契约（RSE 恒等画布=原生、双翻转独立、C5 净、C6 顺序对）；379 键深对比仍恰为 {INPUT.AUGALIGN, OUTPUT_DIR}；dt2 独立合成分布四态≈0.25、画布恒 1024、无翻转路径逐位无操作；注入路径与 eval 路径逐字未动。未发现阻断级问题。

VERDICT(v2.0): PASS
