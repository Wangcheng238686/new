# AUGALIGN-WHU-20261118 G1 独立审核报告 — Mask2Former 臂

- 审核人：G1 独立审核员（ZCode，独立于实现者，全部结论自行验证）
- 日期：2026-11-18
- 预注册契约：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（含 v1.1/v1.2/v1.3 修订；v1.3 仅涉 YOLO 臂，不影响本臂）
- 被审仓库：`/home/wangcheng/project/mmdetection`，**commit ee43aab**（`git rev-parse HEAD` = `ee43aab475ef29a678691c27e0fdc3fc22a20534`），`configs/whu1024/` 工作区干净
- 待审文件：
  - 原始（不动）：`/home/wangcheng/project/mmdetection/configs/whu1024/mask2former_r50_whu1024.py`
  - 对齐（新建）：`/home/wangcheng/project/mmdetection/configs/whu1024/mask2former_r50_whu1024_augalign.py`
- 环境：`/data2/wangcheng/envs/cvt2/bin/python`（python3.9；mmcv 2.1.0 / mmengine 0.10.7 / mmdet 3.3.0=仓内源码 / torch 2.8.0+cu128）
- 审核方式：源码阅读（mmcv/mmdet/mmengine 逐一核对）+ mmengine Config 深对比 + 真实 scope 初始化路径下构建 dataset 并跑真实 WHU 样本 + 合成样本统计实证（N=6000/4000）。验证脚本置于 `/tmp/g1_m2f_audit/`（未触碰被审仓库任何文件）。

---

## 1. 契约条款逐条对照（C1-C6）

| 条款 | 要求 | 对齐 config 实现 | 判定 |
|---|---|---|---|
| C1 画布 | 方法原 run 输入分辨率；M2F 原 run = LSJ-1024 → 1024² | `Resize(scale=(1024,1024), keep_ratio=False)` 无条件回画布 | 符合 |
| C2 hflip 0.5 独立 | 独立掷币 | `RandomFlip(prob=0.5, direction='horizontal')` 独立实例 | 符合（见 §2） |
| C3 vflip 0.5 独立 | 独立掷币 | `RandomFlip(prob=0.5, direction='vertical')` 独立实例 | 符合（见 §2） |
| C4 重采样抖动 | p=0.5 门控；五档 {896..1152} 原生空间 keep_ratio；随后无条件 Resize 回 1024；坐标净恒等=插值退化；图像 INTER_LINEAR、掩码 NEAREST、框线性 | `RandomApply(prob=0.5, [RandomChoiceResize(scales=[(896,896),(960,960),(1024,1024),(1088,1088),(1152,1152)], keep_ratio=True)])` → `Resize((1024,1024), keep_ratio=False)` | 符合（见 §3/§4） |
| C5 禁用清单 | 光度/crop/mosaic 等全关；原 LSJ 的 `RandomResize(0.1-2.0)+RandomCrop(1024)` 整体替换 | 对齐管线 8 项：Load/LoadAnn/RandomApply/Resize/FlipH/FlipV/FilterAnn/Pack——原 RandomResize+RandomCrop 已整体移除，无任何光度/几何其他增强 | 符合 |
| C6 顺序 | 抖动 → 回缩画布 → hflip → vflip | config 顺序逐位一致 | 符合 |
| C6 附注 | 方法组件保留 | `FilterAnnotations(min_gt_bbox_wh=(1e-5,1e-5), by_mask=True)`、`LoadImageFromFile(to_float32=True)`、`PackDetInputs` 与原管线逐参数一致（深对比证据 §5） | 符合 |

## 2. C2/C3 语义等价：两个 RandomFlip 独立掷币、掩码感知翻转

源码证据（独立读取，非采信）：
- mmcv 2.1.0 `transforms/processing.py` L1169-1316：`RandomFlip.__init__` 接受 `prob: float, direction: str`；掷币在 `_choose_direction`（`@cache_randomness`）：direction 为 str 时 `direction_list=[direction, None]`、`prob_list=[0.5, 0.5]`，`np.random.choice` 抽取。**每个实例独立掷币**；对齐 config 中两个 RandomFlip 为两个独立构建的实例（运行时实证 `t_fliph is not t_flipy = True`）。
- `@cache_randomness` 仅在单次 `transform()` 调用内缓存，跨样本重新掷币，不引入相关性。
- **掩码翻转**：mmcv 原版 `_flip` 不处理 `gt_masks`；mmdet 3.3.0 `mmdet/datasets/transforms/transforms.py` L496 定义子类 `RandomFlip(MMCV_RandomFlip)`，覆写 `_flip`（L572-596）增加 `gt_masks.flip(flip_direction)`（L585-588）并翻 gt_bboxes/gt_seg_map。运行时实证（§6）：真实路径实例化的两个 RandomFlip 均为 `mmdet.datasets.transforms.transforms.RandomFlip`（掩码感知版）。

合成实证（N=4000，全链抖动→画布→双翻转，flip 状态由掩码几何反推，nearest 下无歧义）：
- P(hflip)=0.5058，P(vflip)=0.4935，P(h∧v)=0.2525；独立性差 P(h∧v)−P(h)P(v)=+0.0029（95% 噪声范围内）。
- 与 Ours 实跑版（fast150，hflip 0.494/vflip 0.506 实录）语义一致：两次独立 0.5 掷币。

## 3. C4 门控分布：P(恒等)=0.6，其余各 0.1

源码证据：
- 门控：mmcv `transforms/wrappers.py` L604-648 `RandomApply.random_apply()`：`np.random.rand() < self.prob`（p=0.5）；config 传参 `prob=0.5` 正确落入该参数。
- 抽档：mmcv `transforms/processing.py` L1072-1084 `RandomChoiceResize._random_select`：`np.random.randint(len(scales))` —— 五档**均匀**抽取。
- 因此 P(中间尺寸=1024) = 0.5(门控关) + 0.5×0.2(抽中1024) = 0.6；其余各 0.5×0.2=0.1。与契约逐字一致。

合成实证（N=6000，仅抖动段，记录中间尺寸）：

| 中间尺寸 | 实测 | 期望 |
|---|---|---|
| 896 | 0.0988 | 0.1 |
| 960 | 0.1055 | 0.1 |
| 1024 | 0.5950 | 0.6 |
| 1088 | 0.1002 | 0.1 |
| 1152 | 0.1005 | 0.1 |

真实 WHU 样本旁证（§6，30 trials）：末次 Resize 的 `scale_factor` 分布 {1.0:0.70, 0.889:0.10, 0.941:0.03, 1.067:0.13, 1.143:0.03}，与理论 {0.6, 各0.1} 在小样本噪声内一致。

## 4. C4 净恒等与插值退化、掩码 NEAREST

- **图像 INTER_LINEAR**：mmdet `Resize` 默认 `interpolation='bilinear'`（运行时打印 `canvas Resize: (1024,1024) keep_ratio=False interp: bilinear`）；内层 jitter Resize 同默认。
- **掩码 NEAREST**：mmdet `Resize._resize_masks`（transforms.py L186-194）keep_ratio 时 `gt_masks.rescale(scale)`、否则 `resize(img_shape)`；`BitmapMasks.rescale/resize` 默认 `interpolation='nearest'`（`mmdet/structures/mask/structures.py` L298/L311）。WHU 的 CocoDataset `with_mask=True` 默认 bitmap 掩码。
- **框线性**：`_resize_bboxes` 用 `scale_factor` 线性缩放（L196-201）。

合成实证（N=4000 + 五档逐档确定性复测）：
- 坐标净恒等：无翻转试验中 bbox 往返最大误差 **1.5e-5 px**（五档确定性复测 ≤1.53e-5 px）；画布返回后 img 恒为 (1024,1024)。
- 插值退化真实存在：jitter≠1024 且无翻转的试验，`|img−img0|` 均值 0.0011~0.0022（>0，合成图为大块常数区域故数值小；自然图像退化更明显）；而抽中 1024（或门控关）时 605/605 试验逐位恒等——即"降档丢高频/升档柔化、恒等档无损"的分档语义正确。
- 掩码 nearest：4000/4000 试验掩码值域恒为 {0,1}（双线性会出小数衰减）；1px 宽竖线掩码 4000/4000 存活且保持单像素级结构（896 档往返后 400px 覆盖 vs 恒等档 200px，为 nearest 量化边界效应，与契约"掩码 NEAREST 往返量化边界"表述一致）。
- 掩码随抖动同步缩放（lockstep）：6000/6000 试验 `gt_masks.shape == img.shape`（内层 Resize 为掩码感知版的运行时直接证据，见 §7）。

## 5. 单变量纪律：mmengine Config 深对比

命令：`Config.fromfile` 载入两 config 后全键展平深对比（脚本 `/tmp/g1_m2f_audit/verify1_cfgdiff.py`）。结果：

- 仅在对齐侧多出的键：`augalign_scales`（惰性变量，仅被 pipeline 引用，无行为副作用）——预期白名单。
- 值不同的共享键（全部差异，恰为预期白名单）：
  1. `train_pipeline`（管线绑定变量）
  2. `train_dataloader.dataset.pipeline`（管线本体）
  3. `work_dir`
- 仅在原始侧多出的键：**无**。
- 逐键一致性（重点键抽打印核对）：`train_cfg = {IterBasedTrainLoop, max_iters=220725, val_interval=3000, dynamic_intervals=[(365001,368750)]}`（dynamic_intervals 为基座继承且两臂相同，365001>max_iters 不生效）、`param_scheduler = {MultiStepLR, milestones=[196354,212416], gamma=0.1, end=220725}`、`optim_wrapper`（AdamW lr1e-4 wd0.05 + paramwise_cfg + clip_grad + accumulative_counts=4）、`auto_scale_lr`、`default_hooks`（checkpoint: interval=3000, by_epoch=False, save_last=True, max_keep_ckpts=3；**两臂均无 save_best** → 选模机制与原 run 逐键一致）、`model.data_preprocessor`（DetDataPreprocessor, mean/std/bgr_to_rgb, pad_size_divisor=32, pad_mask=True, batch_augments=[BatchFixedSizePad(1024,1024)]）、val/test dataloader 与 CocoMetric 评测器（bbox+segm, ann_file 指向 val/test.json）、`train_dataloader.batch_size=4`、`filter_cfg=None`、`metainfo=classes=('building',)`、`test_pipeline` 与原版逐位相同、数据划分与 `data_root` 不变。

结论：唯一实质变量 = 训练增强块；调度/里程碑/选模/优化器/评测逐键不变。**符合单变量纪律。**

## 6. 运行时可达性（真实 scope 初始化路径）

忠实复现 `tools/train.py` → `Runner.from_cfg` 路径（train.py L110 `Runner.from_cfg(cfg)`；mmengine `Runner.__init__` L389-393 在任何 dataloader/dataset 构建前安装 `DefaultScope`；merged config 的 `default_scope='mmdet'` 来自 `configs/_base_/default_runtime.py` L1）：

命令要点：`init_default_scope('mmdet')` → `DATASETS.build(al.train_dataloader.dataset)`。结果：
- dataset = `mmdet.datasets.coco.CocoDataset`；pipeline Compose = `mmengine.dataset.base_dataset.Compose`（其内部用根注册表 `TRANSFORMS.build` 构造每个变换，与真实 runner 一致）。
- 实例化管线 8 项类路径：
  `mmcv...LoadImageFromFile(to_float32=True)` → `mmdet...LoadAnnotations` → `mmcv...RandomApply` →（内层 `mmcv...RandomChoiceResize`，其 `resize = mmdet.datasets.transforms.transforms.Resize`）→ `mmdet...Resize` → `mmdet...RandomFlip` ×2 → `mmdet...FilterAnnotations` → `mmdet...PackDetInputs`。
- **本地 train_pipeline 定义 + `train_dataloader=dict(dataset=dict(pipeline=...))` 覆盖在 `_base_='./mask2former_r50_whu1024.py'` → LSJ 链继承下生效**：构建出的管线即对齐八元组（非基座 LSJ、非原始七元组）。
- 真实 WHU 样本（idx 0/1/2 × 10 trials）端到端跑通：img 恒 (1024,1024)、gt_masks 恒 (1024,1024)、flip 状态随 trial 变化、`scale_factor` 呈 §3 五值分布——增强在真实数据路径上实际触发。
- 对照：原始 config 的 dataset 同法构建并跑通（其 LSJ 管线 kept 实例数随 trial 波动，见 §8）。

## 7. 框架注意点实证：RandomChoiceResize 内层 'Resize' 的 scope 解析

背景：mmcv `RandomChoiceResize.__init__`（processing.py L1070）通过模块级 `TRANSFORMS.build({'scale':0,'type':'Resize'})` 构造内层变换，而 mmcv 的 `transforms/builder.py` 是 `from mmengine.registry import TRANSFORMS`——即**根注册表**。解析机制（mmengine `build_functions.py` L94-95 + `registry.py` L280-325）：cfg 无 `_scope_` 时经 `switch_scope_and_registry(None)`，若全局 `DefaultScope` 活跃则切换到该 scope 的子注册表。

实证（双向）：
- **真实路径（scope='mmdet' 活跃）**：`rcr.resize = mmdet.datasets.transforms.transforms.Resize`（掩码感知版；§4 的 6000/6000 lockstep 亦为行为级证据）。抖动段掩码与图像同步缩放，随后画布 Resize 把掩码/图像一并恒等化回 1024。
- **无 scope 对照**（`DefaultScope.get_current_instance() is None` 下构建）：`rcr.resize = mmcv.transforms.processing.Resize`（仅图像版），喂入带掩码样本后 **img (896,896) vs mask (1024,1024) 错位**——风险真实存在。
- 结论：对齐 config 经标准 `tools/train.py`/Runner 路径运行时安全（Runner 先装 scope）；此风险为 mmdet3 全栈通病（原 config 的 `RandomResize(resize_type='Resize')` 同机制同风险，原 run 亦走同一路径），**非本次对齐引入**。附带运行守则见 §9-R1。

## 8. M2F 特查

### 8.1 无 RandomCrop 后 FilterAnnotations 行为

源码（`mmdet/datasets/transforms/loading.py` L713-795）：`by_box=True`（默认保留）+ `by_mask=True` → keep = (bbox w,h > 1e-5) ∧ (mask area ≥ min_gt_mask_area=1)；`keep_empty=True` 下全空才返回 None。config 参数与原管线逐参数一致（深对比）。

实证：
- 合成最坏情形（含 1px 线掩码与单像素掩码实例）：五档逐档确定性复测 + 随机 4000 次，**kept 恒 3/3，零误删**（896 最坏档下单像素掩码经 nearest 往返仍存活，area=1 ≥ 1）。
- 真实数据下界：train.json 143,252 实例，min area=5.0 px²（无 area<2）、min bbox w/h=2.83/3.06 px、无 bbox wh≤1e-5——最坏 0.875 缩放下掩码面积 ≥~3.8 px、bbox ≥2.48 px，均远离阈值。
- 真实样本（idx 0/1/2，raw 57/73/2 实例）×10 trials：对齐管线 kept == raw **30/30 零删除**。
- 与原管线对照（同 idx ×10 trials）：原 LSJ 管线因 RandomCrop 裁剪 kept 大幅波动（57→42/17/22/63…、73→24/30/44…、2→1 等）。即对齐臂"无误删"，且按契约移除 crop 后每图保留实例 ≥ 原 run——这是增强对齐的预期语义（crop 本属被替换的 LSJ 增强），非过滤器副作用；登记于 §9-N4 供结果解读。

### 8.2 data_preprocessor / size_divisor 对 1024 画布

- `pad_size_divisor=32`：1024 % 32 = 0，无 pad。
- `batch_augments=[BatchFixedSizePad(size=(1024,1024), pad_mask=True, ...)]`（`mmdet/models/data_preprocessors/data_preprocessor.py` L300+，forward 仅在尺寸不足时 pad，`max(0, dst−w)` 式零填充）：对齐管线 keep_ratio=False 画布化后所有样本恒为 (1024,1024)，该 pad 为**恒等无副作用**；mean/std/bgr_to_rgb 与原 run 逐键一致（§5 深对比覆盖）。
- mask_pad_value/pad_mask 在无 pad 时不触达。

## 9. 问题分级

### 阻断问题
无。

### 非阻断建议
- **N1（运行守则，scope 依赖）**：`RandomChoiceResize`/`RandomResize` 内层 'Resize' 的掩码感知性依赖 `DefaultScope('mmdet')` 在构建时活跃（§7 双向实证）。标准 `tools/train.py` 路径安全；**G2 smoke 及后续所有运行必须走 tools/train.py / Runner.from_cfg 入口**，勿用省略 `init_default_scope('mmdet')` 的自写构建脚本（否则掩码错位静默发生）。此为全栈通病，两臂同险，非对齐缺陷。
- **N2（命名瑕疵）**：对齐 work_dir 字符串 `..._bs2ai8_augalign` 与 merged 实际协议（batch_size=4 × accumulative_counts=4，与原 run 逐键一致）不符，易误读为改了批协议。行为无影响（协议未变），建议（可选）G3 前改名或在归档时注明。
- **N3（选模口径备查）**：两臂 merged `default_hooks.checkpoint` 均无 `save_best`（均 save_last + max_keep_ckpts=3 + 每 3000 iter 存档）——"选模机制与原 run 完全一致"成立；但与 tracking 总览"mmengine save_best=coco/segm_mAP"的表述存在文档层差异，建议在 G2/全量归档时核对原 M2F run 的实际选模口径（不影响本臂两臂一致性）。
- **N4（结果解读登记）**：对齐管线每图保留实例数恒等于 raw，原 LSJ 管线因 crop 会随机删除部分实例（§8.1 对照数据）；判读对齐−原始 paired delta 时知悉该协变量变化系增强对齐的预期部分。
- **N5（meta 备查，无行为影响）**：`scale_factor` meta 记录的是末次 Resize 因子（门控关=1.0；触发时 1024/s∈{0.889,0.941,1.0,1.067,1.143}），非净因子 1.0；M2F 训练/损失不消费该值，val/test 走未改动的 test_pipeline。原 run 同样存在非 1 的 scale_factor（LSJ 随机比例），非对齐引入。

## 10. 结论

Mask2Former 对齐臂满足 G1 复核门三项要求：增强语义与 A 系五元组逐位等价（C1-C6 源码+统计双证）；其余键集 diff 恰为预期（train_pipeline/管线绑定/work_dir + 惰性变量）；无行为副作用（FilterAnnotations 零误删、data_preprocessor 恒等、scope 解析在真实路径下掩码感知）。可进入 G2 smoke。

VERDICT: PASS

---

## v2.0 复审记录

- 复审人：v2.0 契约变更复审子代理（独立于实现者，全部证据自行采集）
- 日期：2026-11-18；预注册依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` 文末「v2.0 契约修订」节（C4' = 抖动整项移除；C1/C2/C3/C5/C6 不变）
- 被审提交：`/home/wangcheng/project/mmdetection` @ **293306d9121f6ce46d5288834ac4e973bfa0915b**（v1.x ee43aab → v2.0 293306d 恰一个提交）
- 环境：`/data2/wangcheng/envs/cvt2/bin/python`（py 3.9.18 / mmengine 0.10.7 / mmcv 2.1.0 / mmdet 3.3.0 仓本体，`sys.path` 置仓根）；复审脚本 `/tmp/audit_v2/{deepdiff_mmdet.py, build_check.py}`（不在被审仓内，未修改被审仓库任何文件）

### 1. 改动范围（git diff v1.x→v2.0）

本臂文件 `configs/whu1024/mask2former_r50_whu1024_augalign.py` 改动恰为：① 删顶层常量 `augalign_scales`；② 删管线 `RandomApply(prob=0.5, [RandomChoiceResize(scales=augalign_scales, keep_ratio=True)])` 整块；③ 头注释标题行 v1.2→v2.0 与抖动移除说明。`to_float32` 载入约定、`FilterAnnotations(min_gt_bbox_wh=(1e-5,1e-5), by_mask=True)` 方法尾段原样保留。原始 config 及其余文件零改动。工作树与 HEAD blob md5 逐字节一致；`git status` 仅无关 untracked `configs/nwpu/`（与 v1.x 相同）。

### 2. 验证证据

- **Config 全键深对比**：orig 386 叶 / aligned 376 叶；键级差异恰为 `train_pipeline`、`train_dataloader.dataset.pipeline`、`work_dir` 三键；`augalign_scales` 已不存在；允许集外零差异（叶子级 only-orig 集合为原 LSJ 的 RandomResize ratio_range/RandomCrop crop_size 等项，only-align 为新管线翻转/画布项——均在被替换管线 list 内）。data_preprocessor、queries 配置、选模/调度均在相等集内。
- **v2.0 管线语义（mmdet scope 实证构建）**：`mmcv.LoadImageFromFile(to_float32) → mmdet.LoadAnnotations → mmdet.Resize((1024,1024), keep_ratio=False, bilinear) → mmdet.RandomFlip(0.5,h) → mmdet.RandomFlip(0.5,v) → mmdet.FilterAnnotations(1e-5, by_mask) → mmdet.PackDetInputs`。断言通过：无抖动块残留；Resize 唯一 keep_ratio=False scale=(1024,1024)；双 RandomFlip 独立实例（`is not`）(0.5,h)/(0.5,v)；顺序合规（FilterAnnotations 在翻转后、方法尾段位置不变）。v1.x 已证独立掷币机制零改动未破坏。
- **真实数据抽验说明**：本轮六臂抽验按任务规格选 maskrcnn 与 rs4d 两臂跑真实数据端到端。本臂判定依据自证链条：git diff 恰为删抖动块 + 全键深对比零被动 + 本臂管线实证构建语义正确（画布 1024²=原 LSJ-1024 口径，RSMamba 类硬画布约束不适用于 m2f 但 data_preprocessor pad 除子整除性同 v1.x 已核）。

### 3. 结论

v2.0 改动恰为 C4 抖动块整项移除（含惰性常量）；非管线键零被动；管线=Resize(1024², keep_ratio=False)+双独立 RandomFlip+方法自有尾段(FilterAnnotations/PackDetInputs)，符合 C4'/C1/C2/C3/C5/C6 与 C6 顺序。非阻断登记：头注释「契约: …C4 重采样抖动…」行未随标题行同步更新（陈旧注释，纯文档瑕疵，无语义影响）。

VERDICT(v2.0): PASS
