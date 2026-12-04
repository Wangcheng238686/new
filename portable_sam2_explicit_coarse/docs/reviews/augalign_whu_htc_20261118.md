# AUGALIGN-WHU-20261118 G1 独立审核报告：HTC (w/o semantic) 对齐臂

- 审核人：G1 独立审核子代理（AUGALIGN-WHU-20261118 家族）
- 日期：2026-11-18
- 预注册契约：`/home/wangcheng/project/new/portable_sam2_explicit_coarse/docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（含 v1.1/v1.2/v1.3 修订段）
- 被审仓库：`/home/wangcheng/project/mmdetection`，HEAD = `ee43aab475ef29a678691c27e0fdc3fc22a20534`（"AUGALIGN-WHU-20261118: 5 aligned configs ..."）
- 待审文件（两份均在 commit ee43aab 内受版本控制，`git diff ee43aab -- configs/whu1024/` 为空 = 工作树未改动；`git status` 仅另有未跟踪无关目录 `configs/nwpu/`）：
  - 原始：`configs/whu1024/htc-without-semantic_r50_fpn_1x_whu1024.py`（145 行，本 commit 首次纳入版本控制，内容即原 run 出处）
  - 对齐：`configs/whu1024/htc-without-semantic_r50_fpn_1x_whu1024_augalign.py`（33 行，新建）
- 环境：`/data2/wangcheng/envs/cvt2/bin/python`；mmdet 3.3.0（本仓源码）、mmengine 0.10.7、mmcv 2.1.0
- 审核方式声明：全程独立执行（源码阅读 + 实际运行验证），未采信实现者任何未经验证的断言。

## 0. 审核范围

按预注册 §6 G1 门三要素：① 增强语义等价（C1–C6）；② 其余键集 diff 恰为预期（单变量纪律）；③ 无行为副作用（含 HTC 特查：with_semantic=False 路径、掩码处理继承、pipeline 运行时可达、画布 800 等价口径）。

## 1. 语义等价（契约 C2/C3/C4/C5/C6）

### 1.1 配置解析（mmengine.Config.fromfile 两份 config）

对齐版 train_pipeline（解析后）：

```
LoadImageFromFile
LoadAnnotations(with_bbox=True, with_mask=True)          # with_seg=False, poly2mask=True
RandomApply(prob=0.5,
  [RandomChoiceResize(scales=[(896,896),(960,960),(1024,1024),(1088,1088),(1152,1152)],
                      keep_ratio=True)])
Resize(scale=(800,800), keep_ratio=False)
RandomFlip(prob=0.5, direction='horizontal')
RandomFlip(prob=0.5, direction='vertical')
PackDetInputs
```

- **C2/C3（hflip/vflip 各 0.5、独立）**：配置用两个独立 `RandomFlip` 变换单元（direction 为字符串），而非单单元 `direction=['horizontal','vertical']`（后者按 mmcv 语义各降为 0.25，配置正确避开了这个陷阱）。源码验证（`mmcv/transforms/processing.py` L1112 起，mmdet 子类 `mmdet/datasets/transforms/transforms.py` L496 起）：`prob=float, direction=str` 时 `_choose_direction` 从 `[direction, None]` 以 p=[0.5,0.5] 做 `np.random.choice`，即 P(该方向翻转)=0.5。两个变换单元各持独立对象与独立随机调用；`cache_randomness` 装饰器仅在 `cache_random_params` 上下文内生效（本训练路径不进入该上下文，mmcv/transforms/utils.py 源码核实），不存在跨单元缓存耦合。**结论：hflip 与 vflip 独立、各 0.5，成立。**
- **C4（重采样抖动）**：`RandomApply(prob=0.5)` 包裹 `RandomChoiceResize`，五档 `(896,896)…(1152,1152)`，`np.random.randint(len(scales))` 均匀抽档（源码 L1001 起）；`keep_ratio=True` 在原生 1024² 方形图上=精确方形缩放；随后无条件 `Resize(scale=(800,800), keep_ratio=False)` 回方法画布。逐项核实：图像插值 `interpolation='bilinear'`（=cv2 INTER_LINEAR，两级 Resize 均为默认值，构建实例打印确认）；掩码 NEAREST（`mmdet/structures/mask/structures.py`：`BitmapMasks.rescale/resize` 默认 `interpolation='nearest'`，mmdet `Resize._resize_masks` 调用时不传参即用默认）；框线性（`_resize_bboxes → gt_bboxes.rescale_(scale_factor)`）。
- **C5（其余增强全关）**：对齐管线中不存在任何光度/HSV/裁剪/mosaic/mixup/copy-paste/erasing/旋转平移剪切透视项；原 WHU 版管线本就只有 Resize+hflip，无被遗漏继承的增强项（见 §1.3 全键 diff）。
- **C6（顺序）**：抖动 → 回缩画布(800) → hflip → vflip，与契约同序。

### 1.2 语义实证（合成 + 统计，脚本 /tmp/htc_audit/{empirical,final_checks}.py）

- **坐标净恒等**：jitter 关闭路径 vs 强制触发五档各档（monkeypatch `random_apply`/`_random_select` 强制），最终 bbox 与直接 1024→800 单次 Resize 的差 **max = 0.00e+00（逐位相等）**；五档最终画布均 (800,800)；bbox-mask IoU 0.991–0.997（仅 NEAREST 亚像素量化）；idx=2（1024→1024 往返）时像素与直接 Resize **逐位相同（mean|diff|=0.0）**，降/升档则像素改变（合成噪声图 mean|diff|=17.8，即真实插值退化）。**与 C4 v1.2"坐标净效应=恒等、真实作用=插值退化"的修正口径逐位一致。**
- **统计（N=3000）**：jitter 触发率 0.5020；五档直方图 [324,292,296,299,295]（均匀，χ²≈2.0）；hflip=0.4967、vflip=0.5117、P(h且v)=0.2473、P(皆不翻)=0.2390（独立期望 0.25），2×2 独立性 χ²(df=1)=2.217 < 3.84（0.05 水平不拒绝独立）。
- **翻转变换正确性**：强制 `_flip` 路径验证 hflip/vflip 下 图像、掩码、bbox 三者同步翻转（图像数组/掩码数组逐位相等，bbox 解析值匹配），一致性 True/True。

### 1.3 语义等价中一个已排除的高风险点（重点核实）

`RandomChoiceResize` 内部以 `TRANSFORMS.build({'scale': 0, type: 'Resize'})` 构造内层 Resize（mmcv 源码 L1085 附近），注册表归属存在解析歧义风险（若解析到 mmcv 原生 Resize，则 gt_masks/gt_bboxes 不被处理 → 抖动触发时图像-掩码错位）。**实测（`init_default_scope('mmdet')` 后按 dataloader 同路径构建）内层解析为 `mmdet.datasets.transforms.transforms.Resize`（mask-aware 版），插值 bilinear、keep_ratio=True**；且真实数据样本（§3）抖动触发时 masks 仍为 (800,800) 且与 bbox 对齐。风险排除。

## 2. 单变量纪律（Config 深对比全键）

方法：`Config.fromfile` 两份 → 递归展平全叶子键对比（脚本 /tmp/htc_audit/diff_cfg.py）。

- **共 187 个叶子键，仅 4 处不同**：
  1. `train_dataloader.dataset.pipeline`（= 增强块，唯一预期变量）；
  2. `work_dir`（augalign 隔离目录，预注册 §5 允许）；
  3. `augalign_scales`（对齐 config 顶层辅助变量，不被任何组件消费，无害）；
  4. 顶层 `train_pipeline` 变量镜像（同为未被消费的 config 空间变量，原 config 解析后同样存在，无害）。
- model / optim_wrapper（含 accumulative_counts=4）/ param_scheduler / default_hooks（save_best='coco/segm_mAP' 选模机制）/ val_dataloader / test_dataloader / test_pipeline / 评测器 / 数据划分文件 **全部逐键相同**（bool 比较为 True）。
- test_pipeline 保持 `Resize(scale=(1333,800), keep_ratio=True)` 原样，评测口径不受对齐影响。
- 微差记录（非问题）：对齐版 `LoadImageFromFile` 未显式写 `backend_args=None`，与原版显式 None 语义完全相同（默认值即 None）。

## 3. 运行时可达（pipeline 覆盖生效）

- 按 Runner 同路径构建真实数据集：`init_default_scope('mmdet')` + `DATASETS.build(cfg.train_dataloader.dataset)` → `CocoDataset(len=2943)`，**生效管线 = [LoadImageFromFile, LoadAnnotations, RandomApply, Resize, RandomFlip, RandomFlip, PackDetInputs]**（原 config 构建为 [LoadImageFromFile, LoadAnnotations, Resize, RandomFlip, PackDetInputs]，即列表整体替换生效，无残留旧增强）。
- 真实样本 40 个：img_shape 全部 (800,800)；抖动触发的末级 scale_factor 落于 {800/896, 800/960, 800/1088, 800/1152} ⊂ 预期五档集合（800/1024=0.78125 档与不触发不可区分，合并计数 ≈ 0.5 触发率，与统计一致）。
- 真实样本打包输出：inputs (3,800,800) uint8；gt_instances.bboxes (57,4)、labels (57,)、masks = BitmapMasks (57,800,800)；`gt_sem_seg` 不存在。训练前向所需字段齐备，无缺键/异常。

## 4. HTC 特查（with_semantic=False 路径）

- **原管线约定**：WHU 版 HTC 基于官方 without-semantic 变体（`configs/htc/htc-without-semantic_r50_fpn_1x_coco.py`），model 中**不定义 semantic_head**（对比 `htc_r50_fpn_1x_coco.py` 才有）；原 train_pipeline 的 `LoadAnnotations(with_bbox=True, with_mask=True)` **不含 with_seg**（继承 `configs/_base_/datasets/coco_instance.py`，逐行核实）。
- **对齐版保留同一约定**：`LoadAnnotations(with_bbox=True, with_mask=True)`，解析后 `with_seg=False`、`poly2mask=True`（BitmapMasks）；不加载任何语义分割图。原管线本就没有 with_semantic 相关 Load 语义，对齐版无丢失。
- **模型侧源码核实**（`mmdet/models/roi_heads/htc_roi_head.py`）：`loss()` 中语义分支由 `if self.with_semantic:` 守卫（`semantic_head is None` 时 `semantic_feat=None`，不访问 `data_sample.gt_sem_seg`）；实测打包样本无 `gt_sem_seg` 属性，路径不受对齐管线影响。
- `configs/_base_/default_runtime.py` 设 `default_scope='mmdet'`，保证 §1.3 的注册表解析在真实训练中同样成立。

## 5. 画布 800 等价口径（C1）

- WHU-1024 三个划分图像尺寸普查（直接解析 COCO json）：train 2943/valid 627/test 2220 张 **全部 1024×1024**（无长方形图）。
- 原 run 管线 `Resize(scale=(1333,800), keep_ratio=True)` 在 1024² 方图上：scale_factor = min(1333/1024, 800/1024) = 0.78125 → **有效训练画布恰为 800×800**（真实样本实测：orig sample0 img_shape=(800,800), scale_factor=(0.78125, 0.78125)）。
- 对齐版画布 `Resize(scale=(800,800), keep_ratio=False)`：不触发抖动时与原 run 几何逐位一致（§1.2 已证 bbox/像素级一致）；触发抖动时坐标净恒等、仅插值退化。**C1"画布=方法原 run 分辨率"对 HTC=800² 的口径成立，测试管线 (1333,800) 不变使评测画布亦与原 run 相同。**

## 6. 问题分级

### 阻断问题
- 无。

### 非阻断建议（登记，不影响 PASS）
1. **训练期 metainfo 的 scale_factor 只记录末级 Resize 因子**（抖动触发时如 0.6944 而非累计 0.78125），且两次 RandomFlip 后 metainfo 仅存最后一次 flip 状态。HTC 训练损失与选模均不消费这些 train 期元信息（test 管线未改、映射用 test 期元信息），无行为副作用；仅提示后续若做 train 期诊断可视化勿直接读这两项。
2. 对齐 config 顶层留有 `augalign_scales`、`train_pipeline` 两个不被消费的变量键——与 mask-rcnn 等兄弟臂同构，保持家族一致性即可，无需改动。
3. `RandomChoiceResize` 内层 Resize 的正确解析依赖 `default_scope='mmdet'`（default_runtime 已设定）；若未来有人在无 scope 上下文中手动构建该管线需注意解析到 mmcv 原生 Resize 的风险（本 run 路径不受影响）。

## 7. 复核命令与证据索引（摘要）

- `git -C /home/wangcheng/project/mmdetection rev-parse HEAD` → ee43aab475ef29a678691c27e0fdc3fc22a20534；`git diff ee43aab -- configs/whu1024/` → 空；`git show --stat ee43aab -- configs/whu1024/` → 两待审文件均在该 commit。
- 源码阅读：`mmcv/transforms/{processing.py(RandomFlip L1112, RandomChoiceResize L1001), wrappers.py(RandomApply L604), utils.py(cache_randomness)}`、`mmdet/datasets/transforms/transforms.py(Resize L135, RandomFlip L496)`、`mmdet/structures/mask/structures.py(BitmapMasks L298/L311 nearest 默认)`、`mmdet/models/roi_heads/htc_roi_head.py(with_semantic 守卫)`、`configs/_base_/datasets/coco_instance.py`、`configs/htc/htc-without-semantic_r50_fpn_1x_coco.py`、`configs/_base_/default_runtime.py`。
- 执行脚本（复核可重放）：`/tmp/htc_audit/diff_cfg.py`（全键深对比）、`/tmp/htc_audit/build_pipeline.py`（注册表解析实证）、`/tmp/htc_audit/empirical.py` + `/tmp/htc_audit/final_checks.py`（合成语义/统计/净恒等/打包）、`/tmp/htc_audit/real_data.py`（真实数据集构建 + 40 样本 + 图像尺寸普查）。被审仓库零改动，仅新增本报告文件。

## 8. 结论

增强块与预注册 A 系五元组契约 C1–C6 逐项等价（含 v1.2 修正后的 C4 真实语义）；全键 diff 恰为 pipeline+work_dir（另两处为无害 config 变量）；HTC without-semantic 路径、掩码 NEAREST、选模机制、测试口径均不受影响；运行时可达性以真实数据实证。无阻断问题。

VERDICT: PASS

---

## v2.0 复审记录

- 复审人：v2.0 契约变更复审子代理（独立于实现者，全部证据自行采集）
- 日期：2026-11-18；预注册依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` 文末「v2.0 契约修订」节（C4' = 抖动整项移除；C1/C2/C3/C5/C6 不变）
- 被审提交：`/home/wangcheng/project/mmdetection` @ **293306d9121f6ce46d5288834ac4e973bfa0915b**（v1.x ee43aab → v2.0 293306d 恰一个提交）
- 环境：`/data2/wangcheng/envs/cvt2/bin/python`（py 3.9.18 / mmengine 0.10.7 / mmcv 2.1.0 / mmdet 3.3.0 仓本体，`sys.path` 置仓根）；复审脚本 `/tmp/audit_v2/{deepdiff_mmdet.py, build_check.py}`（不在被审仓内，未修改被审仓库任何文件）

### 1. 改动范围（git diff v1.x→v2.0）

本臂文件 `configs/whu1024/htc-without-semantic_r50_fpn_1x_whu1024_augalign.py` 改动恰为：① 删顶层常量 `augalign_scales`；② 删管线 `RandomApply(prob=0.5, [RandomChoiceResize(scales=augalign_scales, keep_ratio=True)])` 整块；③ 头注释标题行 v1.2→v2.0 与抖动移除说明。原始 config 及其余文件零改动。工作树与 HEAD blob md5 逐字节一致（本臂 augalign+原始 config 两文件）；`git status` 仅无关 untracked `configs/nwpu/`（与 v1.x 相同）。

### 2. 验证证据

- **Config 全键深对比**：orig 417 叶 / aligned 423 叶；键级差异恰为 `train_pipeline`、`train_dataloader.dataset.pipeline`、`work_dir` 三键；`augalign_scales` 已不存在；允许集外零差异（叶子级差异全位于被替换管线 list 内，含 `backend_args=None` 显式默认等价项，v1.x 已定）。HTC 特有的 InterleavedAssign/mask 交叉结构等模型键均在相等集内。
- **v2.0 管线语义（mmdet scope 实证构建）**：`mmcv.LoadImageFromFile → mmdet.LoadAnnotations → mmdet.Resize((800,800), keep_ratio=False, bilinear) → mmdet.RandomFlip(0.5,h) → mmdet.RandomFlip(0.5,v) → mmdet.PackDetInputs`。断言通过：无抖动块残留；Resize 唯一 keep_ratio=False；双 RandomFlip 独立实例（`is not`）(0.5,h)/(0.5,v)；顺序合规。v1.x 已证独立掷币机制零改动未破坏。
- **真实数据抽验说明**：本轮六臂抽验按任务规格选 maskrcnn 与 rs4d 两臂跑真实数据端到端（同族同管线结构，maskrcnn 实证 scale_factor 恒单值+画布恒 800²+翻转独立 χ²=0.998）。本臂判定依据自证链条：git diff 恰为删抖动块 + 全键深对比零被动 + 本臂管线实证构建语义正确（画布 800² 同 v1.x 口径，with_semantic=False 路径不涉管线）。

### 3. 结论

v2.0 改动恰为 C4 抖动块整项移除（含惰性常量）；非管线键零被动；管线=Resize(800², keep_ratio=False)+双独立 RandomFlip+PackDetInputs，符合 C4'/C1/C2/C3/C5/C6 与 C6 顺序。非阻断登记：头注释「契约: …C4 重采样抖动…」行未随标题行同步更新（陈旧注释，纯文档瑕疵，无语义影响）。

VERDICT(v2.0): PASS
