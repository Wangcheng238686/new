# G1 独立审核报告：AUGALIGN-WHU-20261118 / RS4D-box 对齐臂

> 审核人：G1 独立审核子代理（与实现者无共享上下文，全部证据自行采集）
> 日期：2026-11-18
> 家族：AUGALIGN-WHU-20261118（探针级 → G1 实现复核门）
> 预注册：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（v1.1/v1.2/v1.3 修订均已读；v1.3 仅修订 ultralytics 臂，不改变 mmdet3 臂规格）

## 1. 审核范围与被审对象

| 项 | 值（实测） |
|---|---|
| 被审仓库 | `/home/wangcheng/project/RS4D`（mmdetection 全家桶 fork，mmengine/mmcv2 栈） |
| HEAD commit | `de18c11b476fc8203304294d1354ccb20ee7e7e5`（= 对齐 commit，`git log -1` 实测） |
| 对齐 commit 内容 | `git show de18c11 --stat`：恰好只新增 `configs/rs4d/rs4d_bbox-whu-1024.py`（145 行）与 `configs/rs4d/rs4d_bbox-whu-1024_augalign.py`（37 行），不触碰任何其他文件 |
| 原 config | `configs/rs4d/rs4d_bbox-whu-1024.py`（LSJ-1024：RandomResize 0.1–2.0 keep_ratio + RandomCrop 1024 absolute recompute_bbox + RandomFlip 0.5 horizontal；800ep；bf16 AMP） |
| 对齐 config | `configs/rs4d/rs4d_bbox-whu-1024_augalign.py`（`_base_` 指向原 config） |
| 工作树一致性 | 对齐 config 工作树文件与 HEAD blob md5 相同（`913a9db3…`），被审内容即 commit 内容 |
| 审核环境 | `/data2/wangcheng/envs/cvt2/bin/python`；mmengine 0.10.7、mmcv 2.1.0（site-packages）、mmdet 3.2.0 = fork 本体（PYTHONPATH=/home/wangcheng/project/RS4D 时 `mmdet.__file__` 指向仓内，实测） |
| 独立性声明 | 审核脚本置于 `/tmp/audit_rs4d/`、干净 checkout 重建置于 `/tmp/audit_clean/`，未修改被审仓库任何文件 |

## 2. 逐项检查结果

### 2.1 C2/C3/C4 语义等价（对齐块契约精确性）——通过

对齐块结构（合并后实测 `cfg.train_dataloader.dataset.pipeline`）：

```
LoadImageFromFile(to_float32=True) → LoadAnnotations(with_bbox, with_mask)
→ RandomApply(prob=0.5, [RandomChoiceResize(scales=[(896,896)…(1152,1152)]五档, keep_ratio=True)])
→ Resize(scale=(1024,1024), keep_ratio=False)
→ RandomFlip(prob=0.5, direction='horizontal')
→ RandomFlip(prob=0.5, direction='vertical')
→ FilterAnnotations(min_gt_bbox_wh=(1e-5,1e-5), by_mask=True)
→ PackDetInputs
```

与预注册 §7 mmdet3 统一增强块逐字一致（C=1024）。

**注册表实测解析**（`init_default_scope('mmdet')` + `import_modules_from_strings('mmdet.rs4d')` 后 `mmcv.transforms.Compose(cfg…)` 构建，逐 stage 打印类来源）：

| 组件 | 实际解析类 | 关键属性 |
|---|---|---|
| RandomApply | `mmcv.transforms.wrappers.RandomApply` | prob=0.5 |
| RandomChoiceResize | `mmcv.transforms.processing.RandomChoiceResize`（mmcv 2.1.0 自带） | 内部 `.resize` 解析到 **mmdet fork 的掩码感知 `Resize`**（keep_ratio=True, interpolation='bilinear'）——掩码随抖动同步缩放，不存在"只抖图像不抖掩码"的失配 |
| 画布 Resize | `mmdet.datasets.transforms.transforms.Resize` | (1024,1024), keep_ratio=False |
| 双 RandomFlip | `mmdet.datasets.transforms.transforms.RandomFlip`（mmcv 子类） | (0.5,'horizontal') 与 (0.5,'vertical') 两个独立实例 |
| FilterAnnotations | `mmdet.datasets.transforms.loading` | min_gt_bbox_wh=1e-5, by_box=True(默认)+by_mask=True, keep_empty=True |

**双翻转独立掷币（源码核验）**：mmcv 2.1.0 `processing.py` `RandomFlip._choose_direction`（L1295-1315）在 direction 为字符串时构造 `direction_list=[direction, None]`、`prob_list=[0.5, 0.5]`，每次 `__call__` 经 `@cache_randomness` 新掷一次 `np.random.choice`；管线中 h/v 是两个独立实例、各掷各的币。实测 4000 次：P(h)=0.498，P(v)=0.500，P(h∧v)=0.247，|P(h∧v)−P(h)P(v)|=0.0024 → 独立。垂直翻转正确性单测：bbox y 区间 [480,740] 镜像为 [284,544]，掩码 y extent 同步（±1px 为像素栅格边界约定）。

**掩码 nearest（源码核验）**：mmdet fork `Resize._resize_masks`（`mmdet/datasets/transforms/transforms.py` L155-163）调用 `BitmapMasks.rescale/resize` 且不覆盖 interpolation；`mmdet/structures/mask/structures.py` L298/L311 两者默认 `interpolation='nearest'`。图像走 mmcv `_resize_img` 默认 `'bilinear'`（cv2 INTER_LINEAR）；框走 `rescale_` 线性缩放。与 C4"图像 INTER_LINEAR、掩码 NEAREST、框线性"逐项对应。

**C4 坐标净恒等 + 插值退化（合成实证 3000 次，1024² 合成图 + 不规则 blob 掩码）**：
- 输出形状恒 1024×1024（0/3000 违例）；
- bbox 净恒等：全试次最大偏差 6.1e-05 px（纯 float 往返舍入）；
- 触发率 1531/3000 = 0.510 ≈ 0.5；档位直方图 {896:301, 960:307, 1024:305, 1088:321, 1152:297} 均匀；
- 抖动触发且档位≠1024 的 1226 次中 **1226 次** 掩码发生边界变化（NEAREST 往返量化退化的直接证据）；图像变化率 0.409 ≈ 0.5×4/5（1024→1024 档为逐位恒等，符合预期）；
- 全链（抖动+画布+双翻）2000 次 bbox 与掩码 tight bbox 相干性最差 2.0px（在 nearest 往返与翻转边界约定允许范围内，无失配）。

**C1 画布**：原 run 为 LSJ-1024，画布 C=1024。`Resize(1024,1024,keep_ratio=False)` 无条件精确落 1024²。
**C5 禁用清单**：对齐管线无任何光度/裁剪/mosaic/mixup/旋转等项；FilterAnnotations/PackDetInputs 为方法组件按原样保留。**C6 顺序**：抖动→画布→hflip→vflip，与 Ours 实现同序。
**方形前提**：`/data1/wangcheng/dataset/WHU/2.1 train/train` 共 2943 张，抽样 30 张尺寸全部 (1024,1024) → keep_ratio 五档抖动为精确等比、净恒等严格成立。

### 2.2 单变量纪律（深对比全键）——通过

方法：`Config.fromfile` 双 config 后递归 flatten 全键对比（脚本 `/tmp/audit_rs4d/audit_g1.py` P1）。结果：

- 仅在 ORIG 的键：无；仅在 ALIGN 的键：`augalign_scales`（惰性变量，仅被管线引用，无行为外溢）。
- 值不同的共享键恰 3 个：`train_pipeline`、`train_dataloader.dataset.pipeline`（二者为同一管线的镜像绑定，list 整体替换语义正确）、`work_dir`（对齐臂独立输出目录，预期）。
- 逐项相等（实测 `==`）：`optim_wrapper`（AmpOptimWrapper dtype=bfloat16 + AdamW lr=9.2224e-5 wd=0.05）、`param_scheduler`（LinearLR warmup 50 iter + CosineAnnealingLR, T_max=800, by_epoch）、`train_cfg`（max_epochs=800, val_interval=2）、`default_hooks.checkpoint`（save_best='coco/segm_mAP', rule='greater', interval=1, max_keep_ckpts=5, save_last=True）、`auto_scale_lr`、`find_unused_parameters`、`load_from`、`resume`。
- val/test 管线逐字相同（Resize keep_ratio + Pad 1024 评测画布不动）；train_dataloader 其余字段（batch_size=8、num_workers=8、persistent_workers、ann_file、data_prefix）相同。
- 对齐 config 全文无 `_delete_`、无增强块之外的任何覆盖。

### 2.3 运行时可达——通过（当前工作树）；干净 checkout 失败（见 §3 B1）

- 当前工作树：双 config `Config.fromfile` OK；`custom_imports=['mmdet.rs4d']` 可导入（`mmdet/rs4d/__init__.py` = models+datasets+moe+rotated 合并导出；`WHUInsSegDataset` 在 `mmdet/rs4d/datasets.py:17` 注册）；mmdet scope 下 `Compose` 全 8 级构建成功；`rs4d/rotated.py` 注册的 `RandomRotate`/`ConvertBoxType` 不遮蔽标准变换名，无注册劫持。
- 真实数据集端到端：`DATASETS.build(合并后 train dataset)` → WHUInsSegDataset len=2943；idx 0/1500 正常产出 `3×1024×1024 float32` 样本（57/13 实例），idx 2942（背景-only tile）gt=0 不崩（FilterAnnotations 空 gt 早退路径实测有效）。
- 干净 checkout（HEAD blob 重建于 /tmp/audit_clean）：`Config.fromfile` 直接抛 `ImportError: Failed to import custom modules {'imports': ['mmdet.rsprompter']}`。根因：mmengine 0.10.7 在 `Config.fromfile` 内部即执行 custom_imports（`mmengine/config/config.py` L462-478），而仓内不存在 `mmdet/rsprompter` 模块（`git ls-files mmdet/` 无该路径；`import mmdet.rsprompter` 实测 ModuleNotFoundError）。已提交版本的 `_base_/samseg-maskrcnn.py` L3 仍写着 `mmdet.rsprompter`。

### 2.4 RS4D 特查——通过

- **SAM 蒸馏**：`RSMamba.__init__` 硬编码 `torch.load(models_after_dis/20250227-021854_…_500k/model_parameterskk.pth)`（`mmdet/rs4d/models.py` L1157）。该权重 47MB、git 已跟踪（`git ls-files models_after_dis/…500k/` 有 pth+log）。加载发生在模型构建期，与增强管线无耦合，对齐臂无影响。
- **mask 原型分支输入约定**：本 config 模型为 `SAMSegMaskRCNN(MaskRCNN)`（L1905，backbone_freeze=False + RSMamba + RSFPN + StandardRoIHead），`extract_feat` 标准。硬约束在 backbone：RSMamba `img_size=1024` 固定 pos_embed（L1021-1028），前向 L1248 直接 `x + pos_embed`、无尺寸插值 → 输入必须恰为 1024 画布。原 LSJ 臂经 RandomCrop(1024)+`data_preprocessor.batch_augments=BatchFixedSizePad(1024)` 恒 1024 画布；对齐臂经 `Resize(1024,1024,keep_ratio=False)` 恒精确 1024²，BatchFixedSizePad 退化为零填充恒等（1024 可被 pad_size_divisor=32 整除）。**无副作用，画布约定两臂逐位一致**。
- **FilterAnnotations(by_mask) 行为**：参数两臂逐字相同（by_box 默认 True 同时生效，min_gt_bbox_wh=1e-5）。行为差异仅来自裁剪删除：原臂 RandomCrop(allow_negative_crop=True, recompute_bbox=True) 可裁出全空样本 → keep_empty=True 返回 None 丢样本；对齐臂掩码不消失、不可能触发 None（空 gt tile 走早退保留，150 张背景 tile 继续参与训练，与原臂空 tile 处理一致）。该差异是 C5 禁裁剪的预期语义结果，非副作用。

### 2.5 历史未提交改动登记与风险评估

`git status --porcelain`（剔 pycache 后完整清单）：

| 状态 | 文件 | 内容与定性 |
|---|---|---|
| M | `configs/rs4d/_base_/samseg-maskrcnn.py` | 1 行：custom_imports `mmdet.rsprompter`→`mmdet.rs4d`。WHU campaign 遗留补丁，是两臂 config 解析/训练的**硬依赖**（见 B1） |
| M | `mmdet/rs4d/models.py` | 1 行：蒸馏权重 torch.load 路径 `/mnt/…`→`/home/wangcheng/project/RS4D/models_after_dis/…`（见 B2） |
| ?? | `configs/rs4d/rs4d_bbox-nwpu-1024.py`、`rs4d_prompt-nwpu-1024.py` | NWPU 臂，与本审计无关 |
| ?? | `work_dirs/`、大量 `__pycache__/`（仓无 .gitignore） | 卫生噪音 |

对齐 commit de18c11 未触碰以上任何文件（`git show --stat` 实测仅 2 个新增 config）。两臂在同一下工作树上运行，脏改对两臂**对称生效**，故单变量纪律不受其破坏；风险在于版本出处（见下）。

## 3. 问题分级

### 阻断级（阻断 G3 全量发射；不阻断本臂 G1 判定与 G2 smoke——当前工作树实测可运行）

- **B1（必须先入库修复）**：对齐臂的运行时可达依赖未提交的 `_base_` custom_imports 补丁。干净 checkout `de18c11` 下 `Config.fromfile` 本身即失败（mmengine 在 parse 期执行 custom_imports；`mmdet.rsprompter` 不存在）。commit de18c11 的信息宣称"original WHU config under version control"，但该 commit 单独不可解析、不可训练——版本控制出处不自含。**处置：G3 发射前（建议连同 G2 前）把该 1 行补丁 commit，两臂出处同时闭环。**
- **B2（必须先入库修复）**：`mmdet/rs4d/models.py` 蒸馏路径补丁未提交；干净 checkout 下训练初始化 `torch.load` 将失败（权重本身已 tracked，只差路径行入库）。与 B1 一并 commit。

### 非阻断建议

- S1：仓库缺 `.gitignore`，`__pycache__/`、`work_dirs/` 污染 status；两个 NWPU untracked config 建议入库或移出，降低后续审计噪音。
- S2：对齐 config 头注释引用预注册 v1.2，现行版本文档为 v1.3；v1.3 仅修订 ultralytics 臂实现（§7 #12），mmdet3 规格未变，无需改码，登记备查。
- S3：FilterAnnotations 语义差（原臂可因裁剪丢全空样本、对齐臂不会）已定性为 C5 预期结果，G2 smoke 与全量判读时无需视为异常。
- S4：`LoadImageFromFile` 在 mmdet scope 下解析到 mmcv 实现而非 mmdet 注册版（二者行为等价且两臂同样解析），无不对称，登记备查。

## 4. 审核结论

G1 门三项判据：**增强语义等价**（C1–C6 全部源码+实证核验通过，含双翻转独立、掩码 nearest、坐标净恒等与退化实证）、**其余键集 diff 恰为预期**（仅管线/work_dir/惰性变量）、**无行为副作用**（画布 1024 硬约定、蒸馏加载、FilterAnnotations、选模/调度/AMP 逐键不变）——全部成立。B1/B2 为预先存在的仓库状态问题、对两臂对称、不属于对齐臂实现缺陷，已按治理要求登记为 G3 前置入库条件。

主要证据文件：`/tmp/audit_rs4d/audit_g1.py`（P1 深对比/P2 注册表/P3 合成统计/P4 干净 checkout/P5 数据方形性）、`/tmp/audit_rs4d/ds_check.py`（真实数据集样本）、`/tmp/audit_clean/`（HEAD blob 重建）。

VERDICT: PASS

---

## v2.0 复审记录

- 复审人：v2.0 契约变更复审子代理（独立于实现者，全部证据自行采集）
- 日期：2026-11-18；预注册依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` 文末「v2.0 契约修订」节（C4' = 抖动整项移除；C1/C2/C3/C5/C6 不变）
- 被审提交：`/home/wangcheng/project/RS4D` @ **9aa0d253f7bc0efbedbc438c75dc48b9453d0921**（v1.x de18c11 → v2.0 9aa0d25 恰一个提交，`git log de18c11..9aa0d25` 实测仅此一笔，1 文件 +2/−13）
- 环境：`/data2/wangcheng/envs/cvt2/bin/python`（py 3.9.18 / mmengine 0.10.7 / mmcv 2.1.0 / mmdet 3.2.0=fork 本体，PYTHONPATH=/home/wangcheng/project/RS4D，`mmdet.__file__` 实测指向仓内）；复审脚本 `/tmp/audit_v2/{deepdiff_rs4d.py, runtime_rs4d.py, flipstats.py}`（不在被审仓内，未修改被审仓库任何文件）

### 1. 改动范围（git diff v1.x→v2.0）

`git diff de18c11 9aa0d25` 仅触碰 `configs/rs4d/rs4d_bbox-whu-1024_augalign.py` 一个文件，改动恰为：① 删顶层常量 `augalign_scales`；② 删管线 `RandomApply(prob=0.5, [RandomChoiceResize(scales=augalign_scales, keep_ratio=True)])` 整块；③ 头注释标题行 v1.2→v2.0 与抖动移除说明。原始 config、模型/调度/蒸馏相关代码零改动。本臂两 config 工作树与 HEAD blob md5 逐字节一致。v1.x 登记的 B1/B2 未提交工作树补丁（`configs/rs4d/_base_/samseg-maskrcnn.py` custom_imports `mmdet.rsprompter`→`mmdet.rs4d`；`mmdet/rs4d/models.py` L1157 蒸馏权重 torch.load 路径）**逐字未变**、未被 v2.0 提交触碰、对两臂对称生效——G3 前置入库条件维持，非本臂 v2.0 改动引入。

### 2. 验证证据

- **Config 全键深对比**（当前工作树，custom_imports 补丁对两 config 同链生效、对 diff 对称）：orig 429 叶 / aligned 419 叶；键级差异恰为 `train_pipeline`、`train_dataloader.dataset.pipeline`、`work_dir` 三键；`augalign_scales` 已不存在；逐项相等实测：`train_cfg`(800ep)、`optim_wrapper`(AmpOptimWrapper bf16+AdamW 9.2224e-5)、`param_scheduler`(warmup50+cosine800)、`default_hooks`(save_best='coco/segm_mAP')、`auto_scale_lr`、`find_unused_parameters`、`load_from`、`resume`、`val_dataloader`、`test_dataloader` 全部 True。
- **v2.0 管线语义（mmdet scope 实证构建）**：`mmcv.LoadImageFromFile(to_float32) → mmdet.LoadAnnotations → mmdet.Resize((1024,1024), keep_ratio=False, bilinear) → mmdet.RandomFlip(0.5,h) → mmdet.RandomFlip(0.5,v) → mmdet.FilterAnnotations(1e-5, by_mask) → mmdet.PackDetInputs`。断言通过：无 RandomApply/RandomChoiceResize 残留；Resize 唯一 keep_ratio=False scale=(1024,1024)；双 RandomFlip 独立实例（`is not`）(0.5,h)/(0.5,v)；顺序合规（FilterAnnotations 方法尾段位置不变）。v1.x 已证独立掷币机制零改动未破坏。
- **真实数据抽验（本臂，N=200，seed 20261118，真图真标注端到端）**：WHUInsSegDataset len=2943（`/data1/wangcheng/dataset/WHU`）；200/200 样本 img shape 恒 `(3,1024,1024)`；`data_samples.scale_factor` 集合恒单值 `{(1.0, 1.0)}`（源 1024²→画布 1024²，净尺度比恒 1，无任何抖动分支）；179 个含实例样本 gt_masks 恒 `(1024,1024)` 与图像同步（RSMamba pos_embed 1024 画布硬约束满足，BatchFixedSizePad 退化零填充恒等）。双翻转真实数据复证：P(h)=0.5350、P(v)=0.4400、P(h∧v)=0.2250，2×2 独立性 χ²=0.353（df=3，临界 7.815@0.05）→ 独立未破坏。

### 3. 结论

v2.0 改动恰为 C4 抖动块整项移除（含惰性常量）；非管线键零被动；管线=Resize(1024², keep_ratio=False)+双独立 RandomFlip+方法自有尾段(FilterAnnotations/PackDetInputs)，符合 C4'/C1/C2/C3/C5/C6 与 C6 顺序；真实数据实证 scale_factor 恒定单值 (1.0,1.0)+画布恒定 1024²。非阻断登记：①头注释「契约: …C4 重采样抖动…」行未随标题行同步更新（陈旧注释，纯文档瑕疵，无语义影响）；②B1/B2 未入库状态沿袭 v1.x，仍为 G3 发射前置条件。

VERDICT(v2.0): PASS
