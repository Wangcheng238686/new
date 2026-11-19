# G1 独立审核报告：Mask R-CNN 增强对齐臂（AUGALIGN-WHU-20261118）

- 审核人：G1 独立审核子代理（与实现者无关，独立执行全部验证）
- 日期：2026-11-18
- 家族：AUGALIGN-WHU-20261118；预注册：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（v1.1/v1.2/v1.3 修订段均已读）
- 被审仓库：`/home/wangcheng/project/mmdetection` @ **commit ee43aab475ef29a678691c27e0fdc3fc22a20534**（`git status`：configs/whu1024 相对该 commit 无修改；仅有未跟踪目录 configs/nwpu/，与本臂无关）
- 待审文件：
  - 原始：`configs/whu1024/mask-rcnn_r50_fpn_1x_whu1024.py`（未修改）
  - 对齐：`configs/whu1024/mask-rcnn_r50_fpn_1x_whu1024_augalign.py`（新增）
- 环境：`/data2/wangcheng/envs/cvt2/bin/python`，mmdet 3.3.0（导入自被审仓库本体）、mmcv 2.1.0、mmengine 0.10.7
- 审核方式：源码级审查（mmcv/mmdet 实际安装路径）+ mmengine Config 全键深对比 + 注册表实证解析 + 独立合成样本分布测试（N=3000，seed 20261118，未采信实现者数据）

## 1. 审核范围

逐项核对预注册契约 C1–C6 的语义等价性、单变量纪律（全键 diff）、运行时可达性（pipeline 覆盖生效）、框架陷阱（注册表解析 / 画布口径）。不修改任何被审仓库文件。

## 2. 逐项检查结果

### 2.1 语义等价（契约 C2/C3/C4/C5/C6）

对齐管线（合并后 `train_dataloader.dataset.pipeline`，共 7 项）：
`LoadImageFromFile → LoadAnnotations(with_bbox, with_mask) → RandomApply(prob=0.5, [RandomChoiceResize(scales=五档, keep_ratio=True)]) → Resize((800,800), keep_ratio=False) → RandomFlip(0.5, horizontal) → RandomFlip(0.5, vertical) → PackDetInputs`

**C4 抖动门控与抽档分布（源码 + 实证）**
- `RandomApply`（mmcv 2.1.0 `transforms/wrappers.py` L604–643）：`np.random.rand() < prob`，未触发时原样返回（精确恒等）；`prob=0.5`。
- `RandomChoiceResize`（mmcv `transforms/processing.py` L1001–1102）：`np.random.randint(len(scales))` 对五档均匀抽取，委托内部 Resize 对象。
- 合成测试（N=3000）：触发率 0.5020；**P(净恒等)=0.5967**（未触发 1494 + 触发且抽中 1024 档 296，理论 0.6）；四个非恒等档 896/960/1088/1152 分别 0.1080/0.0973/0.0997/0.0983（理论各 0.1）。与契约一致。

**C4 插值口径（读源码确认）**
- 图像：mmcv/mmdet `Resize` 默认 `interpolation='bilinear'`（cv2 INTER_LINEAR），对齐 config 未覆写 → bilinear。✔
- 掩码：管线级 `Resize` 解析到 **mmdet 子类** `mmdet/datasets/transforms/transforms.py:135`（覆写 `_resize_masks`），`BitmapMasks.rescale/resize` 默认 `interpolation='nearest'`（`mmdet/structures/mask/structures.py` L298/L311）。✔
- 关键陷阱实证：`RandomChoiceResize.__init__` 内部用注册表构建 `resize_type='Resize'`。无 scope 时会落到 **mmcv 原生 Resize（不处理 gt_masks）**；但在真实训练路径（`default_scope='mmdet'`，来自 `_base_/default_runtime.py` L1，Runner 初始化早于 dataloader 惰性构建）下，实证解析到 **mmdet 的 mask-aware Resize**，掩码与图像同步抖动（实测 img/mask shape 同步 1024→{960,1152,…}）。合成样本经完整管线后：恒等分支（未触发或 1024 档，n=1790）的图像/掩码与直接 1024→800（bilinear/nearest）**逐位一致**；抖动分支（非 1024 档，n=1210）图像 1210/1210 发生插值退化、掩码 591/1210（48.9%）出现 NEAREST 往返量化差（NEAREST 往返对二值掩码经常无损，机制在场、幅度有限，符合契约描述）。
- 框线性：两段 Resize 均按 `scale_factor` 线性缩放框；**坐标净恒等实证**：全程 3000 样本中框与"直接 ×(800/1024) 再按记录的翻转重构"的期望值最大偏差 5.68e-14 px（纯浮点舍入）。✔
- 画布：无条件 `Resize(scale=(800,800), keep_ratio=False)` 恒回 800²（3000/3000），无 mosaic/crop 等夹带。✔

**C2/C3 翻转独立掷币（源码 + 实证）**
- `RandomFlip` 解析到 mmdet 子类（`transforms.py:496`，覆写 `_flip` 以 `gt_masks.flip()`/`gt_bboxes.flip_()` 处理掩码与框）；掷币逻辑继承 mmcv `_choose_direction`（`processing.py` L1294–1316）：direction 为 str、prob 为 float 时 `np.random.choice([direction, None], p=[prob, 1-prob])` → P(翻转)=0.5 精确。
- 两个管线条目为**两个独立实例**（实证 `f1 is not f2` False）；`@cache_randomness` 仅在 `cache_random_params` 上下文内缓存（标准训练循环不进入该上下文），且缓存按实例隔离（`__get__` 返回副本 + weakref），无共享状态门控。✔
- 实证（N=3000）：hflip 边际 0.5033/0.4967，vflip 边际 0.4883/0.5117，2×2 联列表独立性 χ²=2.217（df=3，临界 7.815@0.05）→ 与独立一致。✔

**C5 禁用清单**：合并后管线仅含 Load/抖动/画布/双翻转/Pack，无光度、裁剪、mosaic、mixup、copy-paste、erasing、旋转/平移/剪切/透视等。✔
**C6 顺序**：抖动 → 回缩画布 → hflip → vflip，与 Ours 实现（`data/whu_instance_dataset.py` L327–356：门控→抖动（img INTER_LINEAR/掩码 INTER_NEAREST/框线性）→无条件回缩→hflip→vflip）同序同通道口径。Ours 在 s=1024 时整体跳过抖动，对齐版做同尺寸 resize——实证 cv2 同尺寸 bilinear/nearest 均为逐位恒等，两者等价。

### 2.2 单变量纪律（全键深对比）

用 `mmengine.Config.fromfile` 载入两 config，展平全部键深对比（orig 216 键 / aligned 217 键）：
- 差异键恰为：`train_pipeline`（顶层变量）、`train_dataloader.dataset.pipeline`（管线绑定）、`work_dir`（augalign 专用目录）——均在允许集内。
- 另有新增顶层变量 `augalign_scales`（五档列表，仅被本文件 train_pipeline 引用，Runner 不消费未知顶层键，惰性无副作用）。
- 优化器（SGD lr0.02@bs16、accumulative_counts=2、auto_scale_lr.enable=False）、调度（1x、milestones[8,11]）、数据划分（2943/627/2220、metainfo、filter_cfg=None）、评测（bbox+segm、maxDets=100、无 TTA）、选模（`save_best='coco/segm_mAP'`、rule greater、max_keep_ckpts=5、save_last）、模型、val/test 管线全部逐键一致。`train_pipeline_stage2` 与 `custom_hooks` 在两 config 均不存在。✔

### 2.3 运行时可达（pipeline 覆盖生效）

原链路：`mask-rcnn_r50_fpn_1x_coco.py → _base_/datasets/coco_instance.py` 在 `train_dataloader.dataset` 内以 `pipeline=train_pipeline` 绑定（`Resize(1333,800,keep_ratio=True) + RandomFlip(0.5)`）。对齐 config 以 `train_dataloader = dict(dataset=dict(pipeline=train_pipeline))` 覆盖——mmengine 递归 dict 合并对 `pipeline` 键整体替换。实证：合并后 `train_dataloader.dataset.pipeline` 即新 5 元组（7 项管线）；并用数据集真实构建路径 `mmcv.transforms.Compose`（mmdet scope 下）完整构建成功，各类解析顺序：`mmcv.LoadImageFromFile → mmdet.LoadAnnotations → mmcv.RandomApply → mmdet.Resize → mmdet.RandomFlip ×2 → mmdet.PackDetInputs`。✔

### 2.4 框架陷阱自查

- `RandomApply`/`RandomChoiceResize` 均在 mmengine 根注册表可解析（mmcv 2.1.0 注册）；实证构建无报错。✔
- `RandomChoiceResize` 内部 `Resize` 的解析依赖 default scope：`default_scope='mmdet'` 时 → mmdet mask-aware Resize（掩码参与抖动，正确）；无 scope 时 → mmcv Resize（掩码不参与，退化口径）。标准入口 `tools/train.py → Runner.from_cfg` 必然先 `init_default_scope('mmdet')` 再惰性构建 dataloader，真实运行路径安全（已实证）。
- 画布口径：原 run `Resize(scale=(1333,800), keep_ratio=True)` 作用于 1024×1024 方图，实证输出恰为 (800,800)（scale_factor=min(1333/1024,800/1024)=0.78125），与对齐版 `Resize((800,800), keep_ratio=False)` 同画布同插值（恒等分支图像与直接缩放逐位一致，见 2.1）。✔
- 对齐版 `LoadImageFromFile` 未显式写 `backend_args=None`（原版显式 None）——即默认值，等价。

### 2.5 合成分布测试（独立执行）

脚本要点：mmdet scope 下按对齐 config 逐字构建 [RandomApply→RandomChoiceResize] → Resize(800²) → RandomFlip_h → RandomFlip_v，合成 1024² 图像+框+BitmapMasks，N=3000，seed 20261118。结果汇总（详见 2.1）：门控 0.5020；P(净恒等) 0.5967；非恒等档各 ≈0.1；画布恒 800²（3000/3000，img 与 mask 同步）；翻转边际 ≈0.5/0.5 且独立性 χ² 通过；框坐标净恒等（max err 5.68e-14）；恒等分支逐位一致、抖动分支图像/掩码出现重采样退化。实现者的方法论（合成样本分布测试）与我的独立复测方向一致，本次判定以我方独立数据为准。

## 3. 发现的问题

**阻断级：无。**

**非阻断建议：**
1. **[建议-1] `RandomChoiceResize` 内层 Resize 的 scope 依赖**（mmengine 根/子注册表解析差异）：仅在"未初始化 mmdet default scope 就构建管线"的非标准入口下，掩码会不参与抖动（几何仍一致，仅缺 NEAREST 往返退化）。标准 `tools/train.py` 路径安全（已实证）。建议 smoke（G2）照常用标准入口；若未来以自定义脚本构建该管线，须先 `init_default_scope('mmdet')`。此为 mmcv 2.1 框架行为，非本 config 缺陷。
2. **[建议-2] 新增顶层变量 `augalign_scales`**：惰性键，无运行时影响；与"除允许集外逐键一致"的字面口径有一步之遥（属 config 文件书写变量，非 Runner 键），登记备查即可。
3. **[备查] 掩码 NEAREST 往返量化仅在 48.9% 的抖动样本中产生可见差异**：这是 NEAREST 对二值掩码经常无损的固有性质，契约 C4 的机制已如实落地，非缺陷。

## 4. 结论

对齐 config 精确实现 A 系五元组（C1 画布 800² 口径与原 run 等价、C2/C3 独立 0.5、C4 门控 0.5×五档均匀+坐标净恒等+插值退化、C5 全关、C6 同序）；全键 diff 恰为预期集；管线覆盖运行时可达；注册表与画布陷阱均已排除。未发现阻断级问题。

VERDICT: PASS

---

## v2.0 复审记录

- 复审人：v2.0 契约变更复审子代理（独立于实现者，全部证据自行采集）
- 日期：2026-11-18；预注册依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` 文末「v2.0 契约修订」节（C4' = 多尺度/重采样抖动整项移除；C1/C2/C3/C5/C6 不变）
- 被审提交：`/home/wangcheng/project/mmdetection` @ **293306d9121f6ce46d5288834ac4e973bfa0915b**（v1.x ee43aab → v2.0 293306d 恰一个提交）
- 环境：`/data2/wangcheng/envs/cvt2/bin/python`（py 3.9.18 / mmengine 0.10.7 / mmcv 2.1.0 / mmdet 3.3.0 仓本体，`sys.path` 置仓根）；复审脚本 `/tmp/audit_v2/{deepdiff_mmdet.py, runtime_maskrcnn.py, flipstats.py}`（均不在被审仓内，未修改被审仓库任何文件）

### 1. 改动范围（git diff v1.x→v2.0）

`git diff ee43aab 293306d` 仅触碰 5 个 augalign config（本臂：`configs/whu1024/mask-rcnn_r50_fpn_1x_whu1024_augalign.py`，15 行 / +4−11）。本臂改动恰为：① 删顶层常量 `augalign_scales`（五档列表）；② 删管线第 3 项 `RandomApply(prob=0.5, [RandomChoiceResize(scales=augalign_scales, keep_ratio=True)])` 整块；③ 头注释标题行 v1.2→v2.0 与抖动移除说明。原始 config 与其余全部文件零改动。工作树与 HEAD blob 逐字节一致（md5 比对，含原始 config 共 2 文件）；`git status` 仅无关 untracked `configs/nwpu/`（与 v1.x 复核时相同）。

### 2. 验证证据

- **Config 全键深对比**（`mmengine.Config.fromfile` 双载入后递归展平叶子键）：orig 327 叶 / aligned 333 叶；键级差异恰为 `train_pipeline`、`train_dataloader.dataset.pipeline`、`work_dir` 三键（管线 list 整体替换语义）；v1.x 存在的惰性顶层变量 `augalign_scales` 已不存在（aligned 侧确认删除）；允许集外**零差异**。叶子级 only-orig/only-align 全部位于被替换管线 list 内部（含原版 `LoadImageFromFile.backend_args=None` 显式默认值差异，v1.x §2.4 已定等价）。
- **v2.0 管线语义（mmdet scope 实证构建）**：`mmcv.LoadImageFromFile → mmdet.LoadAnnotations → mmdet.Resize(scale=(800,800), keep_ratio=False, interpolation='bilinear') → mmdet.RandomFlip(0.5,'horizontal') → mmdet.RandomFlip(0.5,'vertical') → mmdet.PackDetInputs`。全管线无 `RandomApply`/`RandomChoiceResize`（断言通过）；Resize 唯一、无 keep_ratio 抖动环节；双 RandomFlip 为**两个独立实例**（`is not` 实证），(0.5,h)/(0.5,v) 参数正确，顺序 Resize→h→v 符合 C6。v1.x 已证的 mmcv2 无共享状态掷币机制（每实例独立 `np.random.choice`）未被触碰——改动仅为删项，翻转实现零改动。
- **真实数据抽验（本臂，N=200，seed 20261118，真图真标注端到端）**：CocoDataset len=2943（`/data1/wangcheng/dataset/WHU/`）；200/200 样本 img shape 恒 `(3,800,800)`；`data_samples.scale_factor` 集合恒单值 `{(0.78125, 0.78125)}`（=800/1024，无任何抖动分支）；179 个含实例样本 gt_masks 恒 `(800,800)` 与图像同步。双翻转真实数据复证：P(h)=0.4900、P(v)=0.5150、P(h∧v)=0.2700，2×2 独立性 χ²=0.998（df=3，临界 7.815@0.05）→ 独立未破坏。

### 3. 结论

v2.0 改动恰为 C4 抖动块（含其惰性常量）整项移除；非管线键零被动；管线语义=Resize(800², keep_ratio=False)+双独立 RandomFlip+PackDetInputs，与预注册 C4'/C1/C2/C3/C5/C6 及「画布→hflip→vflip」顺序逐项一致；真实数据实证 scale_factor 恒定单值+画布恒定。非阻断登记：头注释「契约: …C4 重采样抖动…」行未随标题行同步更新（陈旧注释，纯文档瑕疵，无语义影响）。

VERDICT(v2.0): PASS
