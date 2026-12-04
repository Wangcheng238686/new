# G1 独立审核报告：MaskDINO 增强对齐臂（AUGALIGN-WHU-20261118）

> 审核员：G1 独立子代理（独立验证，不采信实现者自述）
> 日期：2026-11-18　家族：AUGALIGN-WHU-20261118　臂：#11 MaskDINO（detectron2 栈）
> 预注册：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（v1.1/v1.2/v1.3 修订均读，C1-C6 + §7 detectron2 条目）

## 0. 审核范围与 commit

- 被审仓库：`/home/wangcheng/project/MaskDINO`，对齐状态 commit **091e050**（"AUGALIGN-WHU-20261118: COCOInstanceAugAlignDatasetMapper …"）。
- 待审文件（均于 091e050 首次入库，`git show 091e050 --stat` 确认改动面 = 5 文件 +107 行，全增量）：
  - `configs/whu/maskdino_R50_whu1024.yaml`（原版 yaml 入库；`_BASE_` 链 `../coco/instance-segmentation/maskdino_R50_bs16_50ep_3s.yaml` → `Base-COCO-InstanceSegmentation.yaml`）
  - `configs/whu/maskdino_R50_whu1024_augalign.yaml`（对齐 yaml，`_BASE_: ./maskdino_R50_whu1024.yaml`）
  - `maskdino/data/dataset_mappers/coco_instance_augalign_dataset_mapper.py`
  - `maskdino/__init__.py`（+1 import）、`train_net.py`（+5 行 elif 分支）
- 环境：`/data2/wangcheng/envs/mdino`（python 3.9，detectron2 0.6 开发副本 `/data2/wangcheng/detectron2-v0.6`，torch 1.13.1+cu117）。
- 登记的仓内历史状态（非本臂改动）：
  - `M configs/coco/instance-segmentation/Base-COCO-InstanceSegmentation.yaml`：把 `STEM_TYPE`/`RES5_MULTI_GRID` 注释掉。两键在 d2 0.6 `defaults.py` 中不存在（grep 0 命中），原注释本就标 "not used"；不注释反而无法 merge（CfgNode 拒绝未知键）→ 属运行必要性补丁、语义惰性，且**两臂共用同一工作树文件，零分叉**。
  - 未跟踪：`train_whu.py`（WHU 训练入口，本臂实际启动脚本）、`train_nwpu.py`、`configs/nwpu/`。
- 证据脚本：`/tmp/g1_maskdino_audit/`（test_configurable / test_cfgdiff / test_dist / test_e2e / test_trainer*.py），未改动被审仓库任何文件。

## 1. 语义等价（契约 C1-C6 + §7 d2 配方）

**from_config 覆盖机制（关键前提）— 生效。**
- 父类 `COCOInstanceNewBaselineDatasetMapper`（`maskdino/data/dataset_mappers/coco_instance_new_baseline_dataset_mapper.py`）`__init__` 带 `@configurable`，签名 `(self, is_train=True, *, tfm_gens, image_format)`，L103 `self.tfm_gens = tfm_gens`；类方法 `from_config` 返回含 `tfm_gens` 的 dict（L111-121）。
- d2 0.6 `detectron2/config/config.py` L180：`from_config_func = type(self).from_config` —— **动态按实例类型解析**，子类 override 必被采用。
- 运行时实证（mdino 环境，`COCOInstanceAugAlignDatasetMapper(cfg, True)` 按train_net.py 同构方式构造）：`m.tfm_gens` = 4 元素对齐列表（RandomApply / ResizeShortestEdge / RandomFlip / RandomFlip(vertical)），**非** LSJ 三件套；`is_train=True`、`img_format=RGB`（与原臂同，基链 Base yaml `INPUT.FORMAT: "RGB"`）。

**五元组逐条款：**
- C1 画布 1024²：`T.ResizeShortestEdge([1024], 1024, sample_style="choice")` 无条件第二级；方形 1024 输入下 `get_output_shape` 给出精确 (1024,1024)，`max(newh,neww)=1024 > 1024` 为假 → 不钳制。
- C2/C3 双 RandomFlip 独立：两枚 `T.RandomFlip(prob=0.5, horizontal=True/False, vertical=False/True)`；d2 0.6 每个 Augmentation 各自 `_rand_range()`（全局 np.random 独立抽样，无共享状态）。合成 3000 次实证独立（见 §5）。
- C4 重采样抖动：`T.RandomApply(T.ResizeShortestEdge([896,960,1024,1088,1152], 1152, "choice"), prob=0.5)`——d2 0.6 `RandomApply.__init__(self, tfm_or_aug, prob=0.5)` **收单个 transform/Augmentation**（augmentation_impl.py L48），实现注释正确；方形输入下五档 newh=neww=s≤1152，`max_size=1152` 永不钳制（s=1152 不大于 1152）→ 五档精确；图像 PIL BILINEAR（=INTER_LINEAR 语义）。坐标净效应恒等：t0 1024→s、t1 s→1024。
- C5 禁用清单：tfm_gens 恰 4 项，无光度/裁剪/mosaic 等；原 LSJ（`build_transform_gen`：RANDOM_FLIP→ResizeScale 0.1-2.0→FixedSizeCrop 1024）完全不进入。
- C6 顺序：抖动→回缩画布→hflip→vflip，与 Ours 实现同序。
- 与预注册 §7 detectron2 条目逐字对上（该条即 `RandomApply([ResizeShortestEdge(choice, [896..1152], max=1152)], 0.5)` → `ResizeShortestEdge([1024], 1024)` → 双 RandomFlip）。

**框架级偏差（实现者已登记，复核确认）：** d2 标注为 polygon 几何变换（坐标线性），掩码在最终画布一次性栅格化，**无 Ours 的掩码 NEAREST 往返量化**；图像退化语义一致。此为 polygon 标注 + 预注册 d2 配方的固有结构差异，非实现缺陷（非阻断）。

## 2. 单变量纪律（逐键深比较）

mdino 环境 `get_cfg()+add_maskdino_config()+merge 两 yaml` 后 `cfg.dump()` 全文 diff：

```
-  DATASET_MAPPER_NAME: coco_instance_lsj          （来自 Base-COCO yaml）
+  DATASET_MAPPER_NAME: coco_instance_augalign
-OUTPUT_DIR: .../maskdino/maskdino_R50_whu1024_bs2ai8_300ep
+OUTPUT_DIR: .../augalign/maskdino/..._augalign
```
**恰为预期两键，别无其他。** 关键不变量两臂逐键核对一致：MAX_ITER 441450、STEPS (392382, 425080)、BASE_LR 1e-4、IMS_PER_BATCH 2、AMP.ENABLED True、CLIP full_model 0.01/NORM 2.0、WARMUP 10、OPTIMIZER ADAMW、BACKBONE_MULTIPLIER 0.1、CHECKPOINT_PERIOD=EVAL_PERIOD=14720、NUM_CLASSES 1、WEIGHTS 同、FILTER_EMPTY_ANNOTATIONS False。

**原 run 出处交叉验证**：与 `/data1/wangcheng/checkpoint/whu1024_baselines/maskdino/maskdino_R50_whu1024_bs2ai8_300ep/config.yaml`（原 run 落盘）diff，除上述两键外仅 YAML anchor 序列化伪差（BBOX_REG_WEIGHTS 锚点展开，值全同）；原 run 日志确认 `DATASET_MAPPER_NAME: coco_instance_lsj`（继承自 Base yaml，无需 --opts）→ 入库原版 yaml 与原 run 实际配置一致，对齐臂"其余逐键不变"成立。

## 3. 运行时可达

- `train_net.py` L207-209 `elif cfg.INPUT.DATASET_MAPPER_NAME == "coco_instance_augalign":` 精确匹配（无前缀/大小写歧义），分支体与 lsj 分支同构。默认值 "MaskDINO_semantic"（maskdino/config.py L16）不触发任何新行为；`git show 091e050 -- train_net.py maskdino/__init__.py` 证实改动为纯增量（各 +1 import、+4 行分支）。
- 注册链：`maskdino/__init__.py` L15 直接 import mapper 模块（与同目录其余 mapper 同一模式，`dataset_mappers/__init__.py` 为空文件、均按路径导入）→ mdino 环境 `from train_net import Trainer` + `Trainer.build_train_loader(cfg)` 实测通过。
- 功能实证（真实 whu_train 注册后）：产出 batch 含 `padding_mask` 键、image (3,1024,1024)、instances 存在——**默认 DatasetMapper（else 分支）不产 padding_mask**，故可反证走的就是 augalign 分支；分支体构造 `isinstance(mp, COCOInstanceAugAlignDatasetMapper)` 亦为 True。
- 模型侧对 mapper 名的唯一消费：`maskdino/maskdino.py` L259 `if 'detr' in self.data_loader` —— "coco_instance_lsj" 与 "coco_instance_augalign" 均不含 'detr'，走同一 `prepare_targets`，无第二行为变量。

## 4. MaskDINO 特查

- **padding_mask**：父 mapper `__call__` L137-142 以全 1 起、`transforms.apply_segmentation`（ResizeTransform 用 NEAREST）、再取反。对齐管线无裁剪/无 pad → 落盘张量恒全 False（docstring 的"全 1"指取反前，措辞不精确、语义正确）。**且模型从不读 `batched_inputs["padding_mask"]`**（maskdino.py 全文无引用；`sem_seg_head(features, targets=...)` 未传 mask，编码器 masks 由特征图/ImageList 推导）——原 LSJ 的 pad 标记在原 run 中同样惰性。两臂 1024 % 32 == 0 → `ImageList.from_tensors` 零补边，内部 mask 全有效，行为逐位一致。
- **DN（DN="seg", DN_NUM=100）批内一致性**：`prepare_targets` 把各图 gt_masks pad 到统一画布 `images.tensor.shape[-2:]`；对齐管线画布结构性恒 1024×1024（方形原生输入 + 无条件回缩，3000/3000 合成 + 真实数据 20 次实测无一例外）→ DN 拼接无尺寸冲突。gt_masks 为 bitmask 张量（真实样本 (57..113, 1024, 1024) uint8），满足 DN=seg 张量化要求。
- **val 路径不受影响**：Trainer 未 override `build_test_loader`（仅 build_train_loader）→ test loader 用 d2 默认 `DatasetMapper(cfg, False)`（MIN_SIZE_TEST 800，两臂同，全量 diff 已证）；augalign `from_config` 仅 `is_train=True` 时覆盖 tfm_gens，`is_train=False` 会落在父类 `build_transform_gen` 的 assert（继承行为，且不可达——该类只在 train 分支以 True 构造）。

## 5. 独立合成分布复测（mdino 环境，N=3000，seed=20261118）

用实际 mapper 实例的 `tfm_gens`（与 `apply_transform_gens` 等价的逐 aug 调用序）：

| 量 | 结果 | 判定 |
|---|---|---|
| 抖动触发率 | 0.4933 | ≈0.5 ✓ |
| hflip / vflip 率 | 0.5057 / 0.5013 | ≈0.5 ✓ |
| P(hflip\|vflip) | 0.5020 | 独立 ✓ |
| 抖动档直方图 | {896:311, 960:280, 1024:283, 1088:298, 1152:308} | 五档齐、均匀、无钳制 ✓ |
| 画布恒 1024² | 3000/3000 | ✓ |
| 净恒等-无操作路径像素级恒等 | True | ✓（未触发放过时 ResizeShortestEdge([1024]) 为真恒等） |
| 触发(s≠1024,无翻转)像素退化 | 19/19 改变 | 插值退化真实 ✓ |

真实 WHU 数据端到端（train 前 5 dict ×4 次 + 30 次重采样）：image 恒 (3,1024,1024)、padding_mask 恒全 False、gt_masks (N,1024,1024)、实例数无丢失（57→57 …101→101，对齐无裁剪符合预期）、掩码面积 269356-269759（±0.07% 栅格化抖动 → 坐标净恒等）。另抽验 3 张 TIF 实际像素 1024×1024，与 json 元数据一致；三 split 全部唯一尺寸 (1024,1024)。

## 6. 问题分级

**阻断项：无。**

非阻断建议（不构成本门否决）：
1. [措辞] mapper docstring "padding_mask 全 1" 应表述为"取反后全 False/无 pad 区域"；语义与运行行为正确且模型不消费。
2. [框架偏差,已登记] s=1024 抖动子档（约占样本 10%）下 d2 PIL 双线性同尺寸重采样非严格像素恒等（抽验 10/40 恒等），而 Ours/mmdet cv2 同尺寸为精确恒等——幅度 ±1 灰度级，仍在"插值退化"语义内，框架级登记。
3. [框架偏差,已登记] polygon 标注无掩码 NEAREST 往返退化（§1 末），d2 配方固有。
4. [启动协议] 本臂入口 `train_whu.py` 未跟踪（历史状态）；其 `--accum` 默认 4，而原 run 为 bs2×accum8=有效 16 —— G2 smoke 及全量启动必须显式 `--accum 8`，否则引入第二变量。
5. [出处保全] Base-COCO yaml 的 M 态（STEM_TYPE/RES5_MULTI_GRID 注释）为 d2 0.6 运行必要性补丁、两臂零分叉，建议尽早 commit 以固化出处；`train_whu.py`/`train_nwpu.py`/`configs/nwpu/` 未跟踪状态一并登记（G3 前 commit 时处理）。
6. [登记] 任务简报提及 "augalign.py 的同目录 yaml"；实际对齐工件为纯 yaml（d2 栈无 .py config），与预注册 §7 detectron2 条目一致，非偏差。

## 7. 结论

五项验证全部通过：增强语义与 A 系五元组及 §7 d2 配方逐条等价（from_config 覆盖机制实证生效）；全量 config 深 diff 恰为 DATASET_MAPPER_NAME+OUTPUT_DIR 两键（且与原 run 落盘 config 交叉验证）；elif 分支 + import 链运行时可达并功能实证；padding_mask/DN/val 三项 MaskDINO 特查无行为副作用；独立合成分布复测与真实数据端到端均符合契约。

VERDICT: PASS

## v2.0 复审记录

- 复审人：v2.0 契约变更复审子代理（detectron2 系三臂，独立执行全部验证）
- 日期：2026-11-18
- 依据：预注册 v2.0 修订段（`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` "# v2.0 契约修订"——用户决策关闭对比算法多尺度增强；C4' = 抖动整项移除；C1/C2/C3/C5/C6 不变，顺序画布→hflip→vflip）。v1.x G1 中 C4 部分作废重审，from_config 覆盖机制、padding_mask/DN/val 特查、elif 可达性等结论沿用复核。
- 被审提交：MaskDINO **06109da**（HEAD，`git log` 实证）。复审脚本 `/tmp/augalign_v2_review/{cfgdiff_mdino,dist_mdino,inject_mdino}.py`（mdino 环境，被审仓库零修改）。

### 1. v1.x→v2.0 提交审查（git diff）

- `git show 06109da`：恰 1 文件 `maskdino/data/dataset_mappers/coco_instance_augalign_dataset_mapper.py`，+1/−9——删 `AUGALIGN_JITTER_SCALES` 常量与 `T.RandomApply(T.ResizeShortestEdge(五档,1152,choice), 0.5)` 整项（`build_augalign_tfm_gens()`），注释更新为 v2.0 说明。与 AdelaiDet 61e3c55 同款改动。**恰为抖动移除，无夹带。** ✔
- 区间 `git diff 091e050..06109da`：仅该 1 文件、无中间 commit；`configs/whu/*.yaml`、`train_net.py`、`maskdino/__init__.py` 零改动。仓内遗留（`M Base-COCO-InstanceSegmentation.yaml` 运行必要性补丁 + 未跟踪 `train_whu.py`/`train_nwpu.py`/`configs/nwpu/`）与 v1.x G1 §0 登记完全一致，无新增。✔
- 代码级 grep：`AUGALIGN_JITTER_SCALES` 与代码内 `RandomApply` 零命中（仅模块 docstring L8 残留 v1.x 契约描述文字，惰性，见登记 S1）。✔

### 2. yaml 深对比（mdino 环境，get_cfg + add_maskdino_config）

重跑 v1.x 同款深对比：展平 **267 键**，差异**恰为** `INPUT.DATASET_MAPPER_NAME`（'coco_instance_lsj'→'coco_instance_augalign'）与 `OUTPUT_DIR`——与 v1.x G1 §2 完全一致（v2.0 未触碰任何 yaml/配置键）。抽查 `MAX_ITER=441450`、`STEPS=(392382,425080)`、`BASE_LR=1e-4`、`IMS_PER_BATCH=2`、`AMP.ENABLED=True`、`EVAL_PERIOD=CHECKPOINT_PERIOD=14720`、`NUM_CLASSES=1`、`WEIGHTS` 同、`FILTER_EMPTY_ANNOTATIONS=False`、`MIN_SIZE_TEST=800`、`INPUT.FORMAT='RGB'` 两臂同值。✔

### 3. v2.0 增强列表语义（三件套）

`build_augalign_tfm_gens()` 实际构建（mdino 环境实证）恰 3 项：

```
[ResizeShortestEdge(short_edge_length=[1024], max_size=1024, sample_style='choice'),
 RandomFlip(prob=0.5, horizontal=True,  vertical=False),
 RandomFlip(prob=0.5, horizontal=False, vertical=True)]
```

- **C1 画布=原生**：1024² 方图上 RSE([1024],1024) 恒等缩放——d2 0.6 单独实证 ResizeTransform(new_h=new_w=1024)、图像逐位恒等；`max(1024,1024) > 1024` 为假不钳制。终态恒 1024²、1024%32=0 零 padding（v1.x §4 沿用），DN 拼接画布结构性恒定。✔
- **C2/C3 双翻转独立**：两枚独立实例、d2 0.6 各自 `_rand_range()`（v1.x §1 机制证明沿用；区间 diff 证明翻转项逐字未动）；分布复测见 §4。✔
- **C5 净**：tfm_gens 恰 3 项；原 LSJ（ResizeScale 0.1-2.0/FixedSizeCrop/单翻转）完全不进入。✔
- **C6 顺序**：画布→hflip→vflip。✔
- **C4' 残留不对称**：Ours 含重采样退化 vs 本臂无——预注册诚实条款登记，非违约。✔
- **MaskDINO 特查沿用**：from_config 覆盖机制（`@configurable` 动态按实例类型解析）不受影响——实证 `COCOInstanceAugAlignDatasetMapper(cfg, True).tfm_gens` = 三件套（非 LSJ 三件套）；padding_mask 无 pad 区域恒性、模型不消费——v1.x §4 结论在"无裁剪/无中间缩放"下只会更干净。✔

### 4. 合成分布抽验（mdino，AugInput 式 `aug_input.apply_augmentations(gens)`，N=4000，seed 20261118）

- 画布：4000/4000 恒 1024×1024。✔
- 四翻转态 (h,v)：(0,0)=948 / (1,0)=1003 / (0,1)=1028 / (1,1)=1021 → **P = 0.2370 / 0.2507 / 0.2570 / 0.2552，各≈0.25**；边际 hflip=0.5060 / vflip=0.5122；χ²(3df)=0.999 < 7.815@0.05（独立）。✔
- 无翻转态 948/948 输出与输入逐位一致（RSE 恒等段 PIL 同尺寸逐位无损——v1.x §6 非阻断项 2 登记的"d2 PIL 同尺寸非严格恒等"在 **RandomApply 抖动档 1024 路径**，v2.0 移除抖动后该路径不复存在，逐位恒等升格为精确）；h/v/hv 态与 numpy 对应翻转逐位相等。✔
- 交叉印证：与 AdelaiDet 两臂（d2 0.1.3 旧式 API）同 seed 同数值——d2 0.6 与 0.1.3 对此三件套 RNG 消费序一致（np.random.choice 单元素档 + 两枚 _rand_range），两栈独立复测互相印证。✔

### 5. 注入路径与 is_train=False（未受 v2.0 影响）

- 区间 diff 证明 `train_net.py` 的 `elif cfg.INPUT.DATASET_MAPPER_NAME == "coco_instance_augalign"` 分支与 `maskdino/__init__.py` import 逐字未动（实证 elif 文本在场、分支内仅以 `is_train=True` 构造）；默认值 "MaskDINO_semantic" 不触发；模型侧 `'detr' in self.data_loader` 唯一消费点两臂同走 `prepare_targets`（v1.x §3 沿用）。✔
- `from_config` 仅 `is_train=True` 时覆盖 `tfm_gens`（现行源码逐行核对）；`is_train=False` 落父类 `from_config`→`build_transform_gen`（LSJ assert 路径，继承行为未改，且该类只在 train 分支以 True 构造——v1.x §4 结论沿用）；test loader 仍 d2 默认 DatasetMapper(cfg, False)、MIN_SIZE_TEST=800 两臂同值。✔

### 6. 非阻断登记

- **S1(v2.0)（文档陈旧）**：mapper 模块 docstring L8-11 与 `maskdino_R50_whu1024_augalign.yaml` 头注释仍描述 v1.x C4 五档抖动（惰性文本，无行为效应；函数内注释已标 v2.0）。建议随下次提交刷新（可连同 v1.x 遗留的 padding_mask 措辞项一并处理）。
- **S2(v2.0)**：Ours vs 对齐臂重采样不对称按预注册诚实条款执行。
- v1.x 非阻断项 4（启动协议 `--accum 8`）、5（遗留文件入版）在 v2.0 下继续有效；G2 smoke 须按 v2.0 重发（旧契约 smoke 已作废）。

### 7. v2.0 判定

v2.0 提交恰为抖动移除（+1/−9 单文件、区间无夹带、翻转/画布项未动）；三件套语义符合 v2.0 契约（RSE 恒等画布=原生 1024、双翻转独立、C5 净、C6 顺序对）；267 键深对比仍恰为 {INPUT.DATASET_MAPPER_NAME, OUTPUT_DIR}；mdino AugInput 式合成分布四态≈0.25、画布恒 1024、无翻转路径逐位无操作（v1.x 的 PIL 同尺寸重采样歧点随抖动移除而消失）；from_config 注入、is_train 分支、test 路径、padding_mask/DN 特查逐字未动。未发现阻断级问题。

VERDICT(v2.0): PASS
