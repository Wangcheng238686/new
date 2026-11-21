# G1 独立审核报告：AUGALIGN v2.3 / FastInst 两臂（WHU/NWPU）

> **终态（R3，2026-11-22，FastInst@`1973fbc`）：双臂 VERDICT: PASS（附发射前登记条件，见 §R3.2）**。历程：R0 FAIL（H0-H5，@`092eac6`）→ R1 FAIL（①②③落地、④部分；⑤死键 ⑥shim 落点错误，@`5980245`）→ R2 FAIL（R1 阻断全关 + STEPS 等比精确；新抓 H7 评测周期未折算，@`a23bf66`）→ R3 PASS（H7 修复，双 yaml 各一行 5000→625，@`1973fbc`）。
> 审核人：G1 独立子代理（独立于实现者；全部证据自行重跑，未采信实现者自验）
> 日期：2026-11-21（R0/R1）/ 2026-11-22（R2/R3）　被审仓：/home/wangcheng/project/FastInst（CVPR23 官方仓 clone；R0=@`092eac6` 7 文件+136 行、R1=@`5980245` 4 文件+59/−13、R2=@`a23bf66` 4 文件+12/−36、R3=@`1973fbc` 2 文件+4/−4，均全增量、工作树 clean）
> 契约依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.0（纯双翻转 C4'：画布→hflip 0.5→vflip 0.5 独立；C5 其余全关）+ v2.1 NWPU 附则 + **v2.3 扩展节**（FastInst：RSE shortest 640/max 853（原 run 主档）+ 双翻转；逐臂独立审核→smoke→EXP 发号）
> 环境实测：dt2 @ `/data2/wangcheng/envs/dt2/bin/python`（py3.9 + torch 1.13.1+cu117；d2 默认解析 0.1.3@`/data2/wangcheng/detectron2-9eb4831`；R1 声明运行模式 = d2 v0.6 路径 `/data2/wangcheng/detectron2-v0.6`，R0/R1 均在此双栈下取证）
> 证据脚本（均 /tmp，未改被审仓一个字节）：`audit_main.py`（R0：merge/深对比/mapper/行为穿透/注册/合成分布）、`audit_model.py`（R0：模型伪前向）、`r1_audit.py`（R1 全套）

## 0. 审核范围

- `fastinst/data/dataset_mappers/fastinst_augalign_dataset_mapper.py`（新，纯双翻转 mapper）
- `fastinst/data/datasets/register_whu_nwpu.py`（新，WHU/NWPU 注册）
- `fastinst/__init__.py`（+3：mapper import）、`fastinst/data/datasets/__init__.py`（+3：register_all() 调用）——**勘误**：任务书所列 `fastinst/data/dataset_mappers/__init__.py` 实为官方仓原有空文件（父 commit `4996a61` 下即 0 字节），本提交未触碰，不构成接线改动（mapper 由 `fastinst/__init__.py` 直接自子模块 import，功能等价）。
- `train_net.py` L156-160（增量 elif `fastinst_augalign`，`is_train=True` 构造；默认值 `fastinst_instance` 不受影响，纯增量 ✔）
- `configs/whu/fastinst_R50_ppm-fpn_1x_whu1024_augalign.yaml`、`configs/nwpu/fastinst_R50_ppm-fpn_1x_nwpu_augalign.yaml`（`_BASE_` 均为官方 `../coco/instance-segmentation/fastinst_R50_ppm-fpn_x3_640.yaml` → `Fast-COCO-InstanceSegmentation.yaml`，DEC_LAYERS=3 链）

---

## 1. 验证项 1：mapper 语义 —— 意图管线正确，**但 override 从未生效（H3，阻断）**

### 1.1 意图增强列表本身：与 v2.3 契约逐字相符 ✔

`build_augalign_augmentations()` = `[T.ResizeShortestEdge([640], 853, "choice"), T.RandomFlip(prob=0.5, horizontal=True), T.RandomFlip(prob=0.5, horizontal=False, vertical=True)]`——恰为「RSE 640/853 + 双翻转」，顺序 画布→hflip→vflip 符合 C6；无 ColorAugSSD/无 crop/无多尺度 choice，C4'/C5 ✔。

### 1.2 d2 0.1.3 transforms 源码确认独立性（要求 1）✔

- `detectron2-9eb4831/detectron2/data/transforms/augmentation_impl.py` L77-101：`RandomFlip.__init__` L86-89 **显式 raise** 若同实例 h+v 并用（"Cannot do both horiz and vert. Please use two Flip instead."）——两实例构造即官方钦定的独立翻转方式；`get_transform` L94 `do = self._rand_range() < self.prob`，`_rand_range` L141-149 → `np.random.uniform`，**每实例每调用独立掷硬币**。
- `augmentation.py` L206-239 `apply_augmentations`：顺序逐实例调 `get_transform`，无共享状态 → 两枚 RandomFlip 四态联合分布 = 两独立 Bernoulli(0.5) 之积。
- `ResizeShortestEdge` L124-169：单元素 `[640]` choice → 恒 640；L163-166 `max_size` 钳制（对 NWPU 非方形图生效，见 §5 实测 (569,853)）。
- （v0.6 同文件 L77-106 逐字同构——两版本 RNG 消费序一致，结论跨版本稳定。）

### 1.3 H3（阻断）：`self.augmentations` 是死属性，对齐增强从未进入运行管线

- 静态：父类 `FastInstInstanceDatasetMapper.__init__`（fastinst_instance_dataset_mapper.py L51-52）存入 **`self.tfm_gens` / `self.tfm_gens_crop`**；`__call__` L110-114 只读这两个属性（全仓 grep：`self.tfm_gens` 消费点 5 处；`self.augmentations` 在父类出现 **0 次**）。子类 L27 `self.augmentations = build_augalign_augmentations()` 新建了一个**无人读取**的属性。
- 实例化实证（dt2，v0.6 栈）：`FastInstAugAlignDatasetMapper(cfg, True)` 后
  - `m.tfm_gens = [RSE((416,448,…,640), 853, choice), RandomFlip()]` ← **原 COCO 配方原样在位**
  - `m.tfm_gens_crop = [RSE((400,500,600), choice), RandomCrop(absolute_range, (384,600))]` ← **crop 分支原样在位**
  - `m.augmentations = [对齐三件套]` ← 死属性。
- 行为学穿透（合成 1024² 样本 ×600 次，`/tmp/audit_fastinst/`）：
  - 输出形状 **248 种**：非 crop 分支散布 416-640 八档方形（多尺度 choice 活跃，违 C4'），crop 分支占比 275/600=45.8%（违 C5）；
  - 其中 46 个 640×640 输出的翻转态：**id=24 / h=22 / v=0 / hv=0**——若 vflip 以 p=0.5 生效，46 例全无 v/hv 的概率 2⁻⁴⁶≈1.4e-14 → **垂直翻转从未发生（违 C3）**。
- 病灶溯源（供修复参考）：该 override 模式移植自 AdelaiDet 对齐 mapper（`adet/data/augalign_dataset_mapper.py` L44 设 `self.augmentation`——AdelaiDet 父类 `DatasetMapperWithBasis` 的属性名恰为单数 `augmentation`，在那边有效）；FastInst 父类属性名不同，模式移植后失效。
- 修复要求：`self.tfm_gens = build_augalign_augmentations()` 且 **`self.tfm_gens_crop = []`**（后者不清空则 50% crop 分支仍违 C5）。

**结论：要求 1 的「意图列表」语义正确，但 mapper 装配使其完全不生效——实际训练增强 = 原 COCO 配方（多尺度 choice 416-640 + 45.8% crop + 仅水平翻转），C3/C4'/C5 三条款违约。**

## 2. 验证项 2：数据注册 —— **H2（阻断）：`filter_images` kwarg 在本机任何 d2 上都不存在**

- `register_whu_nwpu.py` L39-40：`load_coco_json(json_file, image_root, name, filter_images=False)`。实测：
  - dt2 声明环境 d2 0.1.3@9eb4831：`load_coco_json` 签名（coco.py L28）为 `(json_file, image_root, dataset_name=None, extra_annotation_keys=None)`，**无此参数**；
  - 备选 d2 v0.6（`/data2/wangcheng/detectron2-v0.6`，coco.py L30）：同样无此参数；
  - 活体：`DatasetCatalog.get` 5/5 split 全部 `TypeError: load_coco_json() got an unexpected keyword argument 'filter_images'`——注册 lambda 惰性求值，将在**首次构建 dataloader 时使训练当场崩溃**。
- 「同源口径」声明走样：所称同源的 AdelaiDet `adet/data/whu_builtin.py` / `nwpu_builtin.py` **不传** `filter_images`，且显式设 `thing_classes` 与 `thing_dataset_id_to_contiguous_id`；本注册两者皆缺（id 映射可由 `load_coco_json(dataset_name=…)` 自动补齐、语义等价，`thing_classes` 缺失对 COCOEvaluator 基本惰性——登记为非阻断）。
- 全量协议本身：注册处本就无法过滤（0.1.3 时代过滤在 loader 侧），且两 yaml 均设 `DATALOADER.FILTER_EMPTY_ANNOTATIONS: False`（原 COCO 为 True）——**全量协议的意图正确**，但被 H2 崩溃掩埋。json 层基线实测：whu_train 2943 图、nwpu_train 520 图（含空标注图，与 AdelaiDet 口径 2943/520 一致）。
- 路径含空格：`NWPU_ROOT='/data1/wangcheng/dataset/NWPU VHR-10 dataset'`——d2 读链路全程 `os.path.join` + Python 文件 API（无 shell），AdelaiDet 双臂已用同路径实跑佐证；空格本身非问题（因 H2 崩溃无法端到端复证，登记）。
- 修复要求：删去 `filter_images=False` kwarg；建议补 `thing_classes`/id 映射以名副其实地对齐 AdelaiDet 口径。

## 3. 验证项 3：yaml 深对比 —— **H1（阻断）两 yaml 无法 merge**；S4 类数键错位；S5 solver 折算三处偏差

### 3.1 H1：`MODEL.FASTINST.NUM_CLASSES` 不是合法 config 键

- `fastinst/config.py` 全文无 `FASTINST.NUM_CLASSES` 定义；`git grep NUM_CLASSES` 全仓仅 `SEM_SEG_HEAD.NUM_CLASSES` 被消费（`fastinst_head.py` L46、`fastinst_decoder.py` L106），`ROI_HEADS.NUM_CLASSES` 为 d2 惰性键（FastInst 无 ROIHeads）。
- 活体（v0.6 栈 + §6 环境 shim 后）：两 yaml `merge_from_file` 均 `KeyError: 'Non-existent config key: MODEL.FASTINST.NUM_CLASSES'`——**setup() 当场崩溃，配置不可加载**（声明环境 0.1.3 下则更早崩于 import，见 §6）。

### 3.2 剔除非法键后的叶子键全量 diff（程序化 flatten 对比，v0.6 栈）

两臂相对官方 `fastinst_R50_ppm-fpn_x3_640.yaml` 的差异**恰为**：

| 键 | 原 COCO | WHU 臂 | NWPU 臂 | 归类 |
|---|---|---|---|---|
| MODEL.ROI_HEADS.NUM_CLASSES | 80 | 1 | 10 | 类数（**死键，无效**）|
| DATASETS.TRAIN / TEST | coco_2017_* | whu_train / whu_val | nwpu_train / nwpu_val | 数据 |
| INPUT.DATASET_MAPPER_NAME | fastinst_instance | fastinst_augalign | 同左 | INPUT 开关 |
| DATALOADER.FILTER_EMPTY_ANNOTATIONS | True | False | False | 数据全量协议 |
| SOLVER.IMS_PER_BATCH | 16 | 2 | 2 | solver 折算 |
| SOLVER.MAX_ITER | 368750 | 90000 | 19500 | solver 折算 |
| OUTPUT_DIR | output/… | …/whu1024_baselines/augalign/fastinst/… | …/nwpu_vhr10_baselines/augalign/fastinst/… | OUTPUT_DIR |

差异面**无超集泄漏**（无夹带改动）✔；但以下三项使「差异恰为预期」不成立：

- **S4（阻断）类数键错位**：有效键 `MODEL.SEM_SEG_HEAD.NUM_CLASSES` 未设，继承 80。实测（audit_model.py）：`build_model(cfg).sem_seg_head.num_classes = 80`（WHU 应 1 / NWPU 应 10）；矫正为 1/10 后模型链路全通（§4）。修复：两 yaml 改设 `SEM_SEG_HEAD.NUM_CLASSES`（`ROI_HEADS.NUM_CLASSES` 可留作惯例）。
- **S5a STEPS 未折算**：`SOLVER.STEPS=(327778, 355092)` 继承不变，远大于 MAX_ITER（90000/19500）→ **全程恒 LR 1e-4**，原 COCO 配方在 88.9%/96.2% 处双段衰减——调度形状实质改变（家族内 CondInst/MaskDINO 臂继承的是各自已折算的 WHU 原跑 config，无此问题）。
- **S5b 有效 batch 无补偿**：原 bs16 → 2 且无梯度累积（FastInst train_net/config 无 ACCUMULATE 机制，grep 0 命中；家族惯例 MaskDINO `--accum 8` 保有效 16）。LR 未随折算 → 优化动力学偏离原配方。
- **S5c epoch 口径不一**：WHU 90000×2/2943=61.2 ep、NWPU 19500×2/520=75.0 ep（原 COCO 49.9 ep）——折算规则未见陈述，两臂互不一致，需登记或统一。

（非阻断登记：TEST 用 val 做周期选模评测、`whu_test` 已注册留终评另跑——与家族一致；EVAL/CHECKPOINT_PERIOD 5000 与原值/默认等值；SEED 42 继承。）

## 4. 验证项 4：模型链路 —— 矫正 cfg 下构建+伪前向全通 ✔（被审状态 80 类头）

`audit_model.py`（CPU，v0.6 栈，cfg 矫正 = 删非法键 + `SEM_SEG_HEAD.NUM_CLASSES` 1/10 + `WEIGHTS=""`）：

- WHU(1类)/NWPU(10类)：`build_model` 成功，34.08M/34.09M 参数（R50 论文量级 ✔），`head.num_classes` 1/10 ✔；
- 训练伪前向（bs2×3×640×640 + gt_masks）：**22 项损失全部有限**（DEC_LAYERS=3 深监督 3+18+proposal=22 ✔），`sum(losses).backward()` 正常，梯度有限非零；
- 推理分支：输出 100 queries、fields=[pred_masks, pred_boxes, scores, pred_classes] ✔。
- 对照组：按被审 yaml 真实状态（不设 SEM_SEG_HEAD.NUM_CLASSES）构建 → `head.num_classes=80`（§3.2 S4 实证）。

**结论：FastInst 模型代码链路本身健康；两处阻断均在「config 可加载性」与「数据/增强管线」层，修复后无需动模型。**

## 5. 验证项 5：独立合成分布复测 —— 意图管线四态 ≈0.25 ✔（d2 0.1.3 与 v0.6 同构栈实测）

`build_augalign_augmentations()` 经 `T.AugInput + apply_transform_gens`（与被审 mapper 同调用路径），seed 独立于实现者：

| 输入 | N | 输出形状 | P(id) | P(h) | P(v) | P(hv) |
|---|---|---|---|---|---|---|
| WHU 方形 1024² | 20000 | 恒 (640,640) | 0.2469 | 0.2524 | 0.2485 | 0.2523 |
| WHU 方形 1024² | 8000 | 恒 (640,640) | 0.2390 | 0.2509 | 0.2507 | 0.2594 |
| NWPU 非方形 480×720 | 8000 | 恒 (569,853) | 0.2546 | 0.2481 | 0.2517 | 0.2455 |

- 95%CI ±0.0060(N=20000)/±0.0095(N=8000)：N=20000 全态达标；N=8000 复跑中 P(id)=0.239 偏离 2.3σ（边缘），两跑合并与结构独立性（§1.2 两枚独立 `np.random.uniform`）互证，判随机涨落、非独立性缺陷；`other`（不可分类）恒 0（分类参照系精确）。
- NWPU 非方形：短边 640 名义缩放会致长边 960>853 → max_size 钳制恒 (569,853)，与原 run 主档语义一致，四态仍 ≈0.25——**RSE([640],853) 的 NWPU 行为符合 v2.3 规格与 v2.1「原样保留 resize 约定」精神**。
- （同一脚本对**被审 mapper 实例**的穿透复测见 §1.3——四态分布实为 {id,h} 两态，vflip 恒不出现。）

## 6. H0（环境级，阻断）：声明环境 dt2(d2 0.1.3@9eb4831) 无法 import FastInst

- `import fastinst` 在 dt2 默认解析下：`ModuleNotFoundError: No module named 'detectron2.utils.file_io'`（官方仓自带文件 `register_coco_panoptic_annos_semseg.py` L7 需要该模块，0.1.3@9eb4831 无——FastInst 官方代码面向 2021+ 的 d2 main 窗口）。
- 本机唯一另版 `/data2/wangcheng/detectron2-v0.6`（未装入 dt2）：import 可过，但官方基链 config 需 `MODEL.RESNETS.STEM_TYPE/RES5_MULTI_GRID` 两核心默认键（v0.6 `detectron2/config/` grep 0 命中）→ merge `KeyError`，须 shim（本次审计的 shim 仅用于取证，非运行方案）；家族先例 MaskDINO 仓是**在其仓内注释掉这两键**解决的，FastInst@092eac6 未做任何对应处理。
- 结论：**FastInst 双臂当前不存在可运行的 d2 环境**。预注册 v2.3 表格「环境 dt2(已有)」不成立。发射前必须：固定一个能跑官方 FastInst 的 d2（并入库必要的环境补丁，参照 MaskDINO 先例），或在 dt2 内升级 d2 后全家族回归。

## 7. 发现清单汇总

| # | 级别 | 内容 | 位置 |
|---|---|---|---|
| H0 | 阻断(环境) | dt2 的 d2 0.1.3 无法 import FastInst；v0.6 需 shim 两键且非声明环境 | §6 |
| H1 | 阻断 | `MODEL.FASTINST.NUM_CLASSES` 非法键 → 两 yaml merge 崩溃 | yaml L12-13 / fastinst/config.py |
| H2 | 阻断 | `load_coco_json(…, filter_images=False)` kwarg 不存在 → 5/5 split TypeError | register_whu_nwpu.py L39-40 |
| H3 | 阻断 | mapper 死属性 override，对齐增强从未生效（C3/C4'/C5 三违约，行为学实证） | fastinst_augalign_dataset_mapper.py L27 |
| S4 | 阻断 | 有效类数键 SEM_SEG_HEAD.NUM_CLASSES 未设 → 80 类头（应 1/10） | yaml L10-13 |
| S5 | 协议偏离 | STEPS 未折算（恒 LR）/ 有效 batch 2 vs 16 无累积 / epoch 61 vs 75 口径不一 | yaml SOLVER |
| N1 | 非阻断 | 注册缺 thing_classes/id 映射（「同源口径」声明走样）；空格路径未端到端证 | §2 |
| N2 | 非阻断 | `dataset_mappers/__init__.py` 官方本为空文件，任务书"接线"描述与事实不符（无行为影响） | §0 |

## 8. 修复门槛（G1 复审 R1 起点）

1. 环境：确定并固化可运行 d2（含必要的仓内 config 兼容补丁，参照 MaskDINO `STEM_TYPE/RES5_MULTI_GRID` 先例，补丁需入 commit）；
2. yaml：删 `MODEL.FASTINST.NUM_CLASSES`，改设 `MODEL.SEM_SEG_HEAD.NUM_CLASSES: 1/10`；
3. 注册：删 `filter_images` kwarg（补 thing_classes/id 映射以名副其实同源）；
4. mapper：`self.tfm_gens = build_augalign_augmentations()` + `self.tfm_gens_crop = []`；
5. solver：STEPS 按 MAX_ITER 等比折算（或明确登记恒 LR 决策）；批处理补累积或登记有效 batch 偏离；统一/登记 epoch 折算口径；
6. 全部修复后重发 G1 复审（本 R0 结论对 H1-H5 作废条件=逐项修复），G2 smoke 在 R1 PASS 前不得启动。

---

## 9. R0 判定（存档，@092eac6）

### 9.1 WHU 臂（FastInst@092eac6）

验证项 1-5 逐一执行：意图增强列表与 d2 0.1.3 源码级独立性确认合格、合成分布四态 ≈0.25（N=20000 全态入 95%CI）、模型链路（矫正 cfg）构建+伪前向全通；但环境不可运行（H0）、两 yaml 无法 merge（H1）、注册 TypeError（H2）、对齐增强死属性不生效且行为学证实现行管线仍为原 COCO 配方（H3）、类数键错位 80 类头（S4）、STEPS/批处理折算偏离（S5）。六项任一即阻断。不同意进入 G2 smoke。

VERDICT: FAIL

### 9.2 NWPU 臂（FastInst@092eac6）

同 WHU 臂 H0-H3/S4 全部成立（共用 mapper/注册/train_net 分支/非法键）；S5 中 epoch 口径（75 ep）与 WHU（61 ep）不一致另列；唯一臂特定验证点（RSE max_size=853 对非方形图的钳制语义、四态分布 480×720 实测 (569,853) 全态 ≈0.25）本身合格。不同意进入 G2 smoke。

VERDICT: FAIL

---

# R1 复审（2026-11-21 晚，FastInst@`5980245`）

> 实现者声称六项修复全部落地；复审指令三问：a) mapper 行为学穿透；b) yaml merge 干跑+类数生效；c) 注册不再 TypeError。
> 证据：`git show 5980245 --name-status`（4 文件：两 yaml + mapper + register；train_net.py / fastinst/config.py **未动**）+ `/tmp/audit_fastinst/r1_audit.py` 全套活体 + NaN 定位/预训练对照脚本。

## R1.0 声称修复逐项核验

| # | 声称 | 核验结果 |
|---|---|---|
| ① mapper 覆写 `tfm_gens`+`tfm_gens_crop=[]` | **成立 ✔** | diff 确认 L31-32；实例化：`tfm_gens`=三件套（RSE[640]/853+双 RandomFlip）、`tfm_gens_crop=[]`；行为学见 R1.1a |
| ② 注册去 `filter_images` kwarg | **成立 ✔** | diff L40 确认；5/5 split 活体 load OK（R1.1c） |
| ③ 类数键改 `SEM_SEG_HEAD.NUM_CLASSES`、删非法键 | **成立 ✔** | 两 yaml L13-14；merge 后 cfg 值 1/10，`MODEL.FASTINST.NUM_CLASSES` 已不存在；`build_model` 实证 `head.num_classes`=1/10 |
| ④ base 改 x1_576 + STEPS 折算 | **部分成立** | `_BASE_` 改官方 `fastinst_R50_ppm-fpn_x1_576.yaml` ✔、`MODEL.FASTINST.NUM_CLASSES` 删除 ✔、STEPS WHU (65000,80000)@90000 / NWPU (14000,17500)@19500 ✔（衰减恢复，两臂比例一致 ~72%/89%）；但换 base 隐含**规格变更 D3→D1**（DEC_LAYERS 3→1、参数 34.08M→29.60M、test 576/777）——用户知情决策，登记（R1.3-N4）；STEPS 比例与官方 1x 形状（88.9%/96.3%）非等比、epoch 口径 61/75ep 仍不一致——登记（N5） |
| ⑤ `ACCUMULATE_GRAD_ITER=8` 有效 batch 16 | **不成立 ✗（H1'）** | 键写入两 yaml L32，但 `SOLVER.ACCUMULATE_GRAD_ITER` 在 d2 v0.6/0.1.3 与 `add_fastinst_config` 中**均无定义**（v0.6 defaults grep 无此键）→ merge 干跑即 KeyError；且**全仓 grep 零消费代码**（train_net.py 未动，d2 v0.6 Trainer 无原生累积）→ 即使键合法化也只是死键，**梯度累积无任何实现载体** |
| ⑥ RESNETS 两键 shim | **不成立 ✗（H1'）** | shim 落点错误：`STEM_TYPE`/`RES5_MULTI_GRID` 直接写进 yaml L16-17——yacs 语义下 yaml 只能赋**已存在**的键，v0.6 core defaults 无此二键（R0 §6 已证）→ 原样 merge 同样 KeyError。正确落点 = `add_fastinst_config` 加默认键（或 launch 端 preset），本次 commit 未动 config.py。另 `RES5_MULTI_GRID: [1, 2, 4]` 与官方 Fast-COCO 的 `[1, 1, 1]` 不同值（键标注 not used、v0.6 下无行为效应，照抄值有误，N6） |

## R1.1 复审三问实测

**a) mapper 行为学穿透 —— 通过 ✔**
- 实例属性：`tfm_gens` = `[RSE([640],853,choice), RandomFlip(prob=0.5), RandomFlip(prob=0.5,vertical)]`，`tfm_gens_crop` = `[]`（父类 `__call__` 读取的正确属性对）。
- 600 次合成穿透（1024² 方图，与 R0-F 同法）：形状集 **{(640,640)} 唯一**——crop/多尺度形状绝迹（R0 为 248 种形状、45.8% crop）；四态 **id 157 / h 144 / v 143 / hv 156 = 0.2617/0.2400/0.2383/0.2600**（N=600 95%CI ±0.0354，全含 0.25）——**vflip 真实发生且与 hflip 独立**（R0 同测 v/hv 恒 0）。

**b) yaml merge 干跑 + 类数生效 —— 未通过 ✗**
- 原样干跑（无任何预设，`get_cfg()+add_fastinst_config()+merge_from_file`，与 train_net.py 入口同构）：两新 yaml 均 `KeyError: 'Non-existent config key: MODEL.RESNETS.STEM_TYPE'`（首个；预设该键后下一个即 `SOLVER.ACCUMULATE_GRAD_ITER`——三组非法键 `RESNETS.STEM_TYPE`/`RESNETS.RES5_MULTI_GRID`/`SOLVER.ACCUMULATE_GRAD_ITER` 逐一核验均无 schema）。**按现行入口 `python train_net.py --config-file <augalign yaml>` 在声明的 d2 v0.6 路径下仍 setup() 当场崩溃**——R0-H1 同款病，只是换了键。
- 三键预设后（取证 shim）：merge 全过；`SEM_SEG_HEAD.NUM_CLASSES`=1/10 ✔、`DEC_LAYERS`=1（D1）、`MIN_SIZE_TRAIN`=(416..640) 不变（train 增强契约基准未漂）、`MIN_SIZE_TEST`=576/777（D1 官方 test 口径）、STEPS/MAX_ITER 如 ④；深对比（shim 两侧同置）叶子差异集 = {类数/数据×2/mapper 开关/FILTER_EMPTY/OUTPUT_DIR/IMS_PER_BATCH/MAX_ITER/STEPS/RESNETS shim 键}，无超集泄漏 ✔。

**c) 注册不再 TypeError —— 通过 ✔**
- 5/5 split 活体：whu_train 2943 / whu_val 627 / whu_test 2220 / nwpu_train 520 / nwpu_val 130，缺图 0；NWPU 含空格路径（`.../NWPU VHR-10 dataset/positive image set/002.jpg`）端到端实读成功——R0 的 N1 空格登记项随之关闭。

**模型链路（D1 规格，预训练起点）**：WHU(1类)/NWPU(10类) build OK 29.60M（官方 D1 标称 30M）、`head.num_classes` 1/10、训练前向（D1 深监督 3+2×2+proposal=8/10 项）全有限、推理 100 queries。

## R1.2 随机初始化 NaN 现象（新登记 N7，非阻断）

无权重随机初始化的合成冒烟中，D1 训练前向偶发 `ValueError: matrix contains invalid numeric entries`（官方 `matcher.py L161 linear_sum_assignment`，cost 矩阵含非有限值；扫描失败率 0-6/20 且跨进程漂移=非确定偶发；probe 显示 query_locations/pred_logits/pred_masks 入口张量全有限，NaN 产生于 cost 内部分量）。**加载家族统一 ImageNet R-50.pkl（两 yaml `WEIGHTS` 同款，本机 `/data1/wangcheng/checkpoint/whu1024_baselines/pretrained/R-50.pkl`）后 0/20 全过**；崩溃代码为 R0/R1 均未触碰的官方文件，官方 D1 有 COCO 发布模型。判定：随机初始化数值边缘案例，非对齐改动引入；G2 smoke 必须带真实预训练权重首跑以复证。

## R1.3 新登记（非阻断）

- **N1 遗留坏文件**：R0 被审 `configs/nwpu/fastinst_R50_ppm-fpn_1x_nwpu_augalign.yaml`（非法键+x3_640 base+80 类）**未删除**，与新 yaml 并存，发射 harness 引用旧名即踩坑——要求删除或明确弃用标记。
- **N2 命名**：新 NWPU 文件名/OUTPUT_DIR 含 "nwpu1024"——NWPU VHR-10 非 1024 数据集，复制粘贴失察，建议随 R2 更名。
- **N3 归档前缀**：新 NWPU OUTPUT_DIR 用 `/data1/wangcheng/checkpoint/nwpu_baselines/...`，家族三臂（MaskDINO/SOLOv2/CondInst）统一 `nwpu_vhr10_baselines/augalign/...`——归档不一致，建议对齐。
- **N4 规格变更登记**：D3(x3_640, 34M, test 640/853) → D1(x1_576, 30M, test 576/777)，用户决策（官方 README 表两 config 并列发布，D1 为 "1x" 轻档）；论文/表格引用时须按 D1 口径登记。
- **N5 折算口径**：STEPS 比例 ~72%/89%（两臂内部一致）非官方形状等比（88.9%/96.3%）；epoch 61.2/75.0 ep 仍无统一陈述——登记或补折算依据。
- **N6** `RES5_MULTI_GRID: [1,2,4]` 与官方 `[1,1,1]` 不同（惰性键，无行为效应）。
- **N7 引用错误**：NWPU yaml 头引用 `docs/evidence/nwpu_baseline_aug_alignment_prereg_20261118.md`——该文件不存在（NWPU 协议实体 = whu1024 prereg v2.1 附则），应改正引用。

## R1.4 R2 修复门槛

1. **三组键入 schema**：`add_fastinst_config` 增加 `cfg.MODEL.RESNETS.STEM_TYPE="basic"`、`cfg.MODEL.RESNETS.RES5_MULTI_GRID=[1,1,1]`、`cfg.SOLVER.ACCUMULATE_GRAD_ITER=1`（默认=不累积），并从 yaml 移除 RESNETS 两键；
2. **梯度累积实现**：train_net.py Trainer 实现真实累积（loss/ACCUMULATE_GRAD_ITER 缩放 + 每 N iter step/zero_grad，参照 MaskDINO `--accum 8` 语义；AMP 兼容），或删键并登记"有效 batch=2 无累积"决策；
3. 原 yaml merge 干跑（train_net.py 同构入口、v0.6 路径）零异常；
4. N1/N2/N3/N5/N7 清理或登记；
5. 复审通过后 G2 smoke：带 R-50.pkl 真实起点（N7 复证）+ 增强触发 dump + exit 0。

## R1.5 判定

### R1.5.1 WHU 臂（FastInst@5980245）

R0 阻断项修复进度：H1 部分（非法类数键已删 ✔，但新引入三组非法键，merge 干跑仍崩 ✗）、H2 ✔、H3 ✔（行为学实证 vflip 独立生效、crop 绝迹）、S4 ✔（head.num_classes=1 实证）、S5 部分（STEPS ✔、累积无实现 ✗、epoch 口径登记未补）。a/c 两问通过、b 问未通过——配置在声明运行模式下不可加载，G2 smoke 无法启动。不同意进入 G2 smoke。

VERDICT: FAIL

### R1.5.2 NWPU 臂（FastInst@5980245）

与 WHU 臂共用 mapper/注册/入口（H1'/H3/H2/S4 同判定）；臂特定项：类数 10 实证生效 ✔、注册 520/130 空格路径全通 ✔、RSE 非方形钳制语义 R0 已证 ✔；另 N1（旧坏 yaml 未删，本臂专属风险最高）、N2/N3/N7 命名/归档/引用三项未清理。b 问未通过。不同意进入 G2 smoke。

VERDICT: FAIL

---

# R2 复审（2026-11-22，FastInst@`a23bf66`）

> 声称：①RESNETS 两键入 config.py schema ②bs16 直跑免累积（ACCUMULATE_GRAD_ITER 删）③调度等价折算（×2/16）④旧 NWPU 死文件删除 ⑤merge 干跑通过。
> 复核重点（指令）：a) 三键入 schema 后 merge 零 KeyError；b) bs16 有效 batch=16=官方；c) STEPS 等比。
> 证据：`git show a23bf66`（4 文件 +12/−36：两 yaml、config.py +4、删旧 NWPU yaml；工作树 clean）+ `/tmp/audit_fastinst/r2_audit.py` + 数值稳定性系列脚本（dump_c.py / dump_c_gpu.py / sep_probe.py / once_probe.py / hook_probe.py / layer_probe2.py）。

## R2.1 三问实测

**a) merge 干跑 —— 通过 ✔**
- `fastinst/config.py` 尾部新增 `cfg.MODEL.RESNETS.STEM_TYPE='basic'`、`cfg.MODEL.RESNETS.RES5_MULTI_GRID=[1,2,4]`（ACCUMULATE_GRAD_ITER 走删除路线，不入 schema——与"免累积"方案自洽；声称文字"三键"实为两键，无碍）。
- 零 shim、与 train_net.py setup() 完全同构的干跑：两 yaml 均 merge OK；`nc=1/10`、`bs=16`、`ACCUMULATE_GRAD_ITER` 已不在 SOLVER——**R1-H1' 关闭**。

**b) 有效 batch=16=官方 —— 通过 ✔**
- 深差异集（vs 官方 x1_576）：`{FILTER_EMPTY_ANNOTATIONS, DATASETS.TRAIN/TEST, DATASET_MAPPER_NAME, RESNETS.RES5_MULTI_GRID(=schema 默认同值), SEM_SEG_HEAD.NUM_CLASSES, OUTPUT_DIR, SOLVER.MAX_ITER, SOLVER.STEPS}`——**IMS_PER_BATCH 从差异集中消失**（16==官方 16），LR 1e-4 继承，无累积键：每步样本数、LR、优化器与官方逐键一致。

**c) STEPS 等比 —— MAX_ITER/STEPS 通过 ✔；EVAL/CHECKPOINT_PERIOD 未折算（新阻断 H7，见 R2.2）**
- WHU：90000→11250、(65000,80000)→(8125,10000)——1/8 逐项精确；epoch 61.16（=R1 样本总量）。
- NWPU：19500→2438（2437.5 取整 +0.02%）、(14000,17500)→(1750,2188)（1750 精确、2187.5 取整）；epoch 75.02。
- 两臂 STEPS/MAX_ITER 比例 0.722/0.889 与 0.718/0.897 内部一致（N5 沿用登记）。

**回归全绿**：mapper 200 次穿透恒 (640,640)、四态 50/56/54/40（vflip 在场、crop 绝迹）；注册 5 splits 无回归；模型 build nc=1/10（29.60M）+ 预训练前向/推理 OK；N1 关闭（`configs/nwpu/` 仅剩新 yaml）。

## R2.2 H7（阻断）：EVAL/CHECKPOINT_PERIOD 未随折算，选模机制实质退化

- 两 yaml `TEST.EVAL_PERIOD=5000`、`SOLVER.CHECKPOINT_PERIOD=5000` 原样未动。折算后：WHU 11250 iter → 中期 eval **2 次**+final；NWPU 2438 iter → 中期 eval **0 次**（仅 final 1 点）。
- 等价折算应得 EVAL_PERIOD=625（5000×2/16）：WHU 恢复 R1 的 18 点轨迹、NWPU ≈4 点。
- 家族 NWPU 对照：AdelaiDet（CondInst/SOLOv2）`EVAL/CHECKPOINT=1000`@19500=**19 点**；MaskDINO `2600`@78000=**30 点**——家族 NWPU 臂全有密集评测轨迹。
- 违反预注册 §5"选模机制与各方法原 run 完全一致（d2 系原机制）"与 §6 主指标之"val best epoch 轨迹"：NWPU 臂退化为 final-only（无轨迹可言）、WHU 臂 3 点远低于 18 点等价轨迹。
- **修复**：两 yaml `EVAL_PERIOD: 625`、`CHECKPOINT_PERIOD: 625`（或按家族 NWPU 惯例取更密值并登记依据）。

## R2.3 N7 修订（数值现象定性更正，附新证据）

R1-N7"随机初始化数值边缘、预训练无虞"的结论**部分作废**：R1 对照未覆盖真实图像。R2 深挖证据链：
- 触发扩大：真实 WHU 图 + 预训练 R50 下，"同进程连续 build 20 个模型"模式 CPU 9-10/20、GPU 8/20 崩于 matcher（C 矩阵**全 NaN**，起点在 predictor 内部，backbone/pixel_decoder 实测全有限）；噪声图几乎不触发；
- 非确定：同 (seed,图) 跨进程漂移（崩/不崩均现），连续 build 尾段系统性恶化；排除 mapper/pycocotools 进程污染（40 次 mapper-only 后干净前向仍 OK）；
- **决定性**：真实训练形态（build-once 单模型）+ 预训练起点 + 100 次真实图前向（50 图、翻转态多样）**0/100 失败**；
- 崩溃代码为 R0-R2 均未触碰的官方文件（matcher/head），官方有 COCO 发布模型。
- 定性：疑似 torch 1.13.1 下"同进程反复构建/销毁模块树"的病态交互（具体层未定位，非对齐改动引入）；真实发射/G2 smoke（build once）不受影响。G2 smoke 首跑带 R-50.pkl + ≥50 iter 实证（既有门槛条款沿用）。

## R2.4 登记沿用（非阻断，未修未登记部分由本报告承载）

N2 命名 `nwpu1024`（NWPU 非 1024 数据集）、N3 OUTPUT_DIR 前缀 `nwpu_baselines`（家族=`nwpu_vhr10_baselines`）、N4 D3→D1 规格变更（用户决策）、N5 STEPS 形状非官方等比、N6 schema 默认 `[1,2,4]`≠官方 `[1,1,1]`（惰性键，无行为效应）、N7 NWPU yaml 头引用不存在的 prereg 文件。

## R2.5 R3 门槛

1. 两 yaml `EVAL_PERIOD`/`CHECKPOINT_PERIOD` 折算（625 或登记更密值）；
2. R3 干跑核对：轨迹点数（WHU 18 / NWPU ≥4 或按登记口径）+ 全键回归；
3. N2/N3/N7 建议顺手清理（或维持登记）。

## R2.6 判定

### R2.6.1 WHU 臂（FastInst@a23bf66）

R1 遗留 H1'（非法键）关闭、S5b（有效 batch）以 bs16 直跑方案关闭、S5a STEPS 等比精确；a/b 两问通过、c 问 MAX_ITER/STEPS 部分通过；N1 关闭；mapper/注册/模型链路回归全绿。**唯余 H7**：EVAL/CHECKPOINT_PERIOD 未折算，val 轨迹 18 点退化为 3 点，违反 §5 选模不变项。一处 yaml 改动即可关门，改前不同意进入 G2 smoke。

VERDICT: FAIL

### R2.6.2 NWPU 臂（FastInst@a23bf66）

同 WHU 臂 H1'/S5 关闭与回归全绿；臂特定：类数 10 生效、注册 520/130 空格路径 OK、N1 死文件已删。**H7 在本臂最重**：2438 iter 下 0 次中期评测，选模退化为 final-only（家族对照 19-30 点），§5/§6 双违反。改前不同意进入 G2 smoke。

VERDICT: FAIL

---

# R3 复审（2026-11-22，FastInst@`1973fbc`）——终判

> 声称：H7 修复 = 双 yaml 各一行 `EVAL_PERIOD/CHECKPOINT_PERIOD: 5000→625`。
> 改动面核验：`git show 1973fbc` 恰 4 行（2 yaml × 2 键），无夹带，工作树 clean。

## R3.1 单点改动验证（全绿）

- **merge 干跑**（零 shim、train_net.py 同构）：两 yaml OK；`EVAL=625`、`CKPT=625` 入位。
- **轨迹点数核算**（d2 EvalHook 语义：`next_iter%period==0 or is_final`）：
  - WHU：11250 % 625 = 0 → 中期 17 点 + final（与周期重合）= **18 点**——与 R1 轨迹（90k/5000=18 点）等价，与声称精确一致；
  - NWPU：2438 % 625 = 313 → 中期 3 点（625/1250/1875）+ final 独立点 = **4 点**——满足 R2.5 门槛（≥4 点），与 AdelaiDet-NWPU 19 点、MaskDINO 30 点同属"多点评测选模"形态，final-only 退化消除。
- **最终深差异集**（vs 官方 x1_576，恰 11 键、两臂同构）：`{SEM_SEG_HEAD.NUM_CLASSES(类数), DATASETS.TRAIN/TEST(数据), INPUT.DATASET_MAPPER_NAME(INPUT 开关), DATALOADER.FILTER_EMPTY_ANNOTATIONS(全量协议), OUTPUT_DIR, SOLVER.MAX_ITER/STEPS/CHECKPOINT_PERIOD + TEST.EVAL_PERIOD(solver 族折算), MODEL.RESNETS.RES5_MULTI_GRID(schema 键，惰性)}`——无超集泄漏；`IMS_PER_BATCH` 不在集合内（=官方 16）。
- **sanity 闭环**：mapper 三件套 + `tfm_gens_crop=[]`、注册 nwpu_train 520 条——无回归。

## R3.2 关闭状态与发射前登记条件

R0 五阻断（H1 非法键/H2 注册 kwarg/H3 死属性/S4 类数键/S5 solver）+ R1 复发项 + R2-H7 至 @`1973fbc` 全部关闭；四要素验证链（增强语义等价/键集 diff 恰为预期/无行为副作用/模型链路/合成分布）R0-R3 累计闭合。**附条件（发射前义务，非阻断）**：

1. **G2 smoke 按实弹条件**：R-50.pkl 预训练起点 + ≥50 iter 实证（N7' 数值现象的 build-once 0/100 实证为依据）+ 增强触发 dump（尺度恒 640/四态翻转日志或样本落盘）+ bs16@48G 显存主张实证 + exit 0；
2. **登记沿用**（论文/复核引用时知悉）：N2 文件名 `nwpu1024`（NWPU 非 1024 数据集）；N3 OUTPUT_DIR 前缀 `nwpu_baselines`（家族=`nwpu_vhr10_baselines`）；N4 规格 = **FastInst-D1 R50**（x1_576：DEC_LAYERS=1、29.60M、test 576/777，非 R0 初版的 D3）；N5 STEPS 形状 ~72%/89%（两臂一致，非官方 88.9%/96.3% 等比）；N6 `RES5_MULTI_GRID=[1,2,4]`（schema 默认，≠官方 Fast-COCO [1,1,1]，惰性无行为效应）；N7 NWPU yaml 头引用 `nwpu_baseline_...prereg_...md`（文件不存在，协议实体=whu1024 prereg v2.1 附则）；
3. **发射门**：v2.3 治理条款——EXP 发号后待用户命令发射。

## R3.3 终判

### R3.3.1 WHU 臂（FastInst@1973fbc）

R0-H1/H2/H3/S4/S5、R1-H1'（三组非法键）、R2-H7（评测/存档周期折算）逐项关闭；val 轨迹 18 点恢复等价；最终键集恰为预期族；mapper 双翻转行为学实证（四态≈0.25、crop/多尺度绝迹）；类数 1 实证生效；模型链路（D1 规格）构建+前向+推理全通。同意进入 G2 smoke（附 R3.2 条件）。

VERDICT: PASS

### R3.3.2 NWPU 臂（FastInst@1973fbc）

同 WHU 臂全部阻断项关闭；臂特定项全过：类数 10 实证、注册 520/130 空格路径端到端、N1 死文件已删、RSE 非方形钳制 (569,853) 语义实证、val 轨迹 4 点（final-only 退化消除）。同意进入 G2 smoke（附 R3.2 条件）。

VERDICT: PASS
