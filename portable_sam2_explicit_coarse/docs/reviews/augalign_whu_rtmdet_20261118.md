# G1 独立审核报告：RTMDet-Ins-S 增强对齐臂（AUGALIGN-WHU-20261118）

- 审核员：G1 独立子代理（与实现者无关，全部证据自行执行取得）
- 日期：2026-11-18
- 被审仓库：`/home/wangcheng/project/mmdetection`，commit **ee43aab**（`ee43aab475ef29a678691c27e0fdc3fc22a20534`），工作区干净（仅存在审核前已有的未跟踪目录 `configs/nwpu/`，与本臂无关；审核未修改被审仓库任何文件）
- 待审文件：
  - 原始（锚，不动）：`configs/whu1024/rtmdet-ins_s_300e_whu1024.py`
  - 对齐版：`configs/whu1024/rtmdet-ins_s_300e_whu1024_augalign.py`
- 预注册契约：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（v1.1 画布=方法原 run 分辨率；v1.2 C4 真实语义=坐标净恒等/插值退化；C1-C6）
- 环境：`/data2/wangcheng/envs/cvt2/bin/python`，mmdet 3.3.0（仓库源码优先）、mmengine 0.10.7、mmcv 2.1.0

## 1. 审核范围与方法

按预注册 §6 G1 门三要求：增强语义等价、其余键集 diff 恰为预期、无行为副作用。全部检查用工具实际执行：`mmengine.Config.fromfile` 解析两 config 全继承链后逐键深对比；在 `init_default_scope('mmdet')`（与 Runner 行为一致，`default_runtime.py: default_scope='mmdet'`）下按 `BaseDataset` 的真实构建路径实例化管线；合成 1024² 样本 N=4000 统计；读取真实 `train.json`（143,252 标注）与真实图像端到端取样；并逐个审阅 `Resize`/`RandomApply`/`RandomChoiceResize`/`FilterAnnotations`/`PipelineSwitchHook` 的实现源码（含 mmcv 侧）。

## 2. 逐项检查结果

### 2.1 增强语义等价（C1-C6）

对齐块（两段管线相同）：
`LoadImageFromFile → LoadAnnotations(with_bbox, with_mask, poly2mask=False) → RandomApply(prob=0.5, [RandomChoiceResize(scales=[(896,896)…(1152,1152)], keep_ratio=True)]) → Resize(scale=(640,640), keep_ratio=False) → RandomFlip(prob=0.5, horizontal) → RandomFlip(prob=0.5, vertical) → FilterAnnotations(min_gt_bbox_wh=(1,1)) → Pad(size=(640,640), pad_val=dict(img=(114,114,114))) → PackDetInputs`

| 条款 | 结果 | 证据 |
|---|---|---|
| C1 画布=640 | 通过 | 原版训练画布 640（继承链 `rtmdet-ins_s_8xb32-300e_coco.py` 的 Pad/RandomCrop 640），test 管线 `Resize((640,640), keep_ratio=True)+Pad(640)`。对齐版 `Resize((640,640), keep_ratio=False)`，实测最终输入恒为 (3,640,640) |
| C2 hflip 0.5 独立 | 通过 | 两个独立 `RandomFlip` 实例；N=4000 合成统计：h 边际 1990/4000=0.4975 |
| C3 vflip 0.5 独立 | 通过 | v 边际 2024/4000=0.506；联合四态 {(0,0):965, (1,0):1011, (0,1):1045, (1,1):979}≈各 25%，与抖动触发态无相关 |
| C4 抖动 p=0.5，五档 {896..1152} 原生空间 keep_ratio 后无条件回 640，坐标净恒等 | 通过 | 触发 2023/4000=0.506；档位直方图 {442,374,402,406,399}≈均匀；逐档坐标恒等：5 档分别与"直接 Resize 1024→640"对比，max|Δbbox|≤3.05e-05 px（float32 舍入级），多边形 Δ=0.000e+00（精确）；退化真实存在：s≠1024 时图像与直接缩放逐位不同（N=4000 中 1621 例 = 触发且非 1024 档，全部图像改变；未触发与 1024 档逐位相同，1024 档=设计内恒等档） |
| C5 其余增强全关 | 通过 | 对齐管线仅含上列 9 个变换；无 HSV/颜色/裁剪/mosaic/mixup/copy-paste/erasing/旋转平移剪切透视/LSJ |
| C6 顺序 抖动→画布→h→v | 通过 | 管线顺序即此（构建后 transform 类序列实测打印确认） |

补充语义核查（实现源码级）：
- `RandomApply`/`RandomChoiceResize` 不在 mmdet 仓库内定义，由 mmcv 2.1.0 注册进 mmengine 根注册表；在 `default_scope='mmdet'` 下解析为 mmcv 外壳 + **mmdet 的 `Resize` 内核**（实测 `RandomChoiceResize.resize.__class__` = `mmdet.datasets.transforms.transforms.Resize`）。这一点关键：mmcv 裸 `Resize` 完全不处理 `gt_masks`；mmdet 子类经 `@autocast_box_type` 做 HorizontalBoxes `rescale_+clip_`、`PolygonMasks.rescale/resize`，框与掩码同步变换（合成测试框/多边形双恒等即是证明）。
- keep_ratio 档内缩放为方形→方形精确缩放：WHU train 全部 2,943 张图均为 1024×1024（train.json 实测 `image size set={(1024,1024)}`），无 letterbox 分支。
- 越界 GT（11.9% 标注轻微出画布）：两次线性缩放+clip 与一次缩放+clip 收敛同值（clip 与等比线性变换可交换）；真实数据取样实测 bbox max=640.0。

### 2.2 单变量纪律（深对比）

`Config.fromfile` 解析后递归深对比两 config 全键：**50 条差异路径全部落在预期内**，无任何第三变量：

1. `train_pipeline` / `train_dataloader.dataset.pipeline`（11 项 mosaic 管线 → 9 项对齐管线，即被替换的增强块本体）；
2. `train_pipeline_stage2` / `custom_hooks[1].switch_pipeline`（原 stage2：RandomResize(640,0.5-2.0)+RandomCrop(640)+HSV+flip → 对齐同构管线）；
3. `work_dir`（对齐 run 独立目录，预期）；
4. 新增惰性顶层常量 `augalign_scales`（仅被两段管线引用，无独立运行时效应）。

其余逐键相同（diff 为空）：model 全部、val/test dataloader 与 evaluator、optim_wrapper（含 `accumulative_counts=64`）、param_scheduler、train_cfg（max_epochs=300, dynamic_intervals=[(280,1)]）、default_hooks（含 save_best='coco/segm_mAP'、max_keep_ckpts=3）、`custom_hooks[0]` 即 **EMAHook 逐字相同**：`{'type':'EMAHook','ema_type':'ExpMomentumEMA','momentum':3.125e-06,'update_buffers':True,'priority':49}`（micro-iter 换算 1-(1-2e-4)^(1/64)=3.1253e-06，取位 3.125e-06，与原版完全一致，见 §3 观察 4）。`custom_hooks` 整表重定义（mmengine 列表整替），确认无残留/重复 hook。

PipelineSwitchHook：`switch_epoch=280` 与原版相同；`switch_pipeline` 指向对齐 stage2；**stage1 与 stage2 逐元素相等**（实测 `train_pipeline == train_pipeline_stage2` 为 True）→ E280 切换为无害 no-op，与 config 注释声明一致。

### 2.3 两段管线与 dataloader 绑定三处一致性

实测三项均为 True：
1. `train_dataloader.dataset.pipeline == train_pipeline`（对齐版显式 `pipeline=train_pipeline`）；
2. `custom_hooks[1].switch_pipeline == train_pipeline_stage2`（覆盖继承链，非 base 的 mosaic 版）；
3. `train_pipeline == train_pipeline_stage2`。

### 2.4 方法组件保留与 FilterAnnotations 行为

- `LoadAnnotations(with_bbox=True, with_mask=True, poly2mask=False)`：原样保留（与原版/官方 RTMDet-Ins 一致）。**poly2mask=False 的已知雷区（RLE GT 不兼容，见 c98c1ab 城市 dataset 修复史）在本数据集不适用**：train.json 143,252 条 segmentation 全为 polygon(list) 格式、RLE=0（实测）。
- `FilterAnnotations(min_gt_bbox_wh=(1,1))`：原样保留，位置移至翻转后（原 stage2 在 crop 后、HSV 前；翻转不改变框尺寸，语义等价）。
- `Pad(size=(640,640), pad_val=dict(img=(114,114,114)))`：原样保留；实测为 no-op（图已恰为 640²，`np.array_equal` 通过）。
- 无裁剪路径误删核查：默认参数 `by_box=True, by_mask=False, keep_empty=True`（与原版用法相同）。合成测试：原生 1.4px 框（→0.875px@640）被删、2px 框（→1.25px@640）保留，阈值语义为严格 `>1`。**数据集实测：train 全部标注 min bbox=(2.83, 3.06)px 原生 → (1.77, 1.91)px@640 > 1，对齐路径零误删**（w/h≤1.6px 的标注数=0）；原 stage2 同阈值同 640 空间（且其 crop 反而会新增碎片框源），故对齐臂删除风险≤原版。339 张空标注图两版行为一致（`filter_cfg=None` 全量训练，FilterAnnotations 对 0 框早退不触发 keep_empty）。真实数据端到端取样同一 idx 多次 GT 实例数恒定（57/58/50），佐证无删除。

### 2.5 运行时可达

1. 对齐 train pipeline 全 9 变换在 mmdet scope 下全部构建成功（类解析序列实测打印，含 mmcv 外壳→mmdet 内核的关键解析）。
2. **switch_pipeline 以 PipelineSwitchHook 的确切导入路径（`from mmcv.transforms import Compose`）构建成功并跑通合成样本**——hook 在 `before_train_epoch` 且 `epoch>=280` 时执行 `train_loader.dataset.pipeline = Compose(self.switch_pipeline)`（`mmdet/engine/hooks/pipeline_switch_hook.py`，persistent_workers=True 的重启处理已内置，与原版机制相同）；`init_default_scope('mmdet')` 由 Runner 依 `default_scope='mmdet'` 设置，注册表跨仓解析可达。
3. 真实数据端到端：`DATASETS.build(对齐 train_dataloader.dataset)` 成功（CocoDataset, len=2943），8 次取样全部 (3,640,640)，`scale_factor` 出现 0.625/0.714(=640/896)/0.588(=640/1088) 等——抖动在真实数据流中实际触发，无异常。

## 3. 问题分级

**阻断：无。**

非阻断观察（均不影响判定，登记备查）：
1. **scale_factor 元数据在抖动样本为 (640/s, 640/s) 而非累计 (0.625, 0.625)**（第二次 Resize 覆盖而非复合）。已核查训练路径无消费者：RTMDet/RTMDetIns 头与 mask target 不读该键；`data_preprocessor.py:626` 属 `batch_augments=None`（RTMDet 配置即 None）的禁用路径；引用处余为 test_mixins/point_rend 等测试路径（test 管线无抖动，不受影响）。且此为预注册 §7 对 mmdet3 六臂统一处方的固有行为，非本臂实现偏差。
2. **LoadImageFromFile 省略 `backend_args`**（原版显式 `backend_args=None`）：mmcv 默认即 None，运行时逐位等价，仅文本差异。
3. **掩码退化语义**：poly2mask=False → PolygonMasks 线性坐标缩放，净恒等精确（Δ=0），不做 Ours 的掩码 NEAREST 往返量化；图像双线性往返退化确实存在（s≠1024 逐位可测）。此为预注册 §7 已登记的框架等价差异（C4 的"掩码 NEAREST"描述对应 Ours 实现侧）。
4. EMA momentum 3.125e-06 vs 精确换算 3.1253e-06（相对差 ~0.01%）：原版同值，臂间无差异，仅记录。
5. FilterAnnotations 位置在翻转后（原 stage2 在 HSV 前）：对框尺寸无影响的变换，前后语义等价，已实测佐证。

## 4. 结论

对齐版相对原版的全部差异恰为"训练增强块替换 + work_dir"，A 系五元组语义（hflip/vflip 独立 0.5、五档原生空间重采样抖动 p=0.5 坐标净恒等=插值退化、其余增强全关、画布 640、顺序 C6）经源码审阅、合成统计与真实数据端到端三重验证成立；EMAHook/PipelineSwitchHook/方法组件逐字或语义等价保留；运行时可达。单变量纪律满足。

VERDICT: PASS

---

## v2.0 复审记录

- 复审人：v2.0 契约变更复审子代理（独立于实现者，全部证据自行采集）
- 日期：2026-11-18；预注册依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` 文末「v2.0 契约修订」节（C4' = 抖动整项移除；C1/C2/C3/C5/C6 不变）
- 被审提交：`/home/wangcheng/project/mmdetection` @ **293306d9121f6ce46d5288834ac4e973bfa0915b**（v1.x ee43aab → v2.0 293306d 恰一个提交）
- 环境：`/data2/wangcheng/envs/cvt2/bin/python`（py 3.9.18 / mmengine 0.10.7 / mmcv 2.1.0 / mmdet 3.3.0 仓本体，`sys.path` 置仓根）；复审脚本 `/tmp/audit_v2/{deepdiff_mmdet.py, build_check.py}`（不在被审仓内，未修改被审仓库任何文件）

### 1. 改动范围（git diff v1.x→v2.0）

本臂文件 `configs/whu1024/rtmdet-ins_s_300e_whu1024_augalign.py`（23 行 / +4−19）改动恰为：① 删顶层常量 `augalign_scales`；② **两段管线各一处**删除——`train_pipeline` 与 `train_pipeline_stage2` 中各删一个 `RandomApply(prob=0.5, [RandomChoiceResize(scales=augalign_scales, keep_ratio=True)])` 块；③ 头注释标题行 v1.2→v2.0 与抖动移除说明。`custom_hooks`（EMAHook+PipelineSwitchHook）、`poly2mask=False`、FilterAnnotations/Pad 方法尾段原样保留。原始 config 及其余文件零改动。工作树与 HEAD blob md5 逐字节一致；`git status` 仅无关 untracked `configs/nwpu/`（与 v1.x 相同）。

### 2. 验证证据

- **Config 全键深对比**：orig 454 叶 / aligned 408 叶；键级差异恰为 5 键：`train_pipeline`、`train_pipeline_stage2`、`train_dataloader.dataset.pipeline`、`custom_hooks`（其 `switch_pipeline` 引用 stage2 对象，同一改动的镜像）、`work_dir`——与 v1.x 允许集一致；`augalign_scales` 已不存在；允许集外零差异。
- **v2.0 管线语义（mmdet scope 实证构建，两段各自断言）**：stage1 与 stage2 均为 `mmcv.LoadImageFromFile → mmdet.LoadAnnotations(poly2mask=False) → mmdet.Resize((640,640), keep_ratio=False, bilinear) → mmdet.RandomFlip(0.5,h) → mmdet.RandomFlip(0.5,v) → mmdet.FilterAnnotations(min_gt_bbox_wh=(1,1)) → mmdet.Pad(size=(640,640), pad_val=img=(114,114,114)) → mmdet.PackDetInputs`，两段同构（PipelineSwitchHook@280ep 切换仍为无害 no-op）。断言通过：两段均无 RandomApply/RandomChoiceResize 残留；Resize 各唯一 keep_ratio=False scale=(640,640)；双 RandomFlip 独立实例（`is not`）(0.5,h)/(0.5,v)；`cfg.custom_hooks[1].switch_pipeline == cfg.train_pipeline_stage2` 绑定成立，hooks 序列 [EMAHook, PipelineSwitchHook] 不变。v1.x 已证独立掷币机制零改动未破坏。
- **真实数据抽验说明**：本轮六臂抽验按任务规格选 maskrcnn 与 rs4d 两臂跑真实数据端到端（同族同结构，maskrcnn 实证 scale_factor 恒单值+画布恒定+翻转独立）。本臂判定依据自证链条：git diff 恰为两段各删一处抖动块 + 全键深对比零被动 + 本臂两段管线实证构建语义正确（画布 640²=方法原生分辨率，Pad(640) 在 Resize 精确落 640²后退化为零填充恒等）。

### 3. 结论

v2.0 改动恰为 C4 抖动块整项移除（两段管线各一处，含惰性常量）；非管线键零被动；管线=Resize(640², keep_ratio=False)+双独立 RandomFlip+方法自有尾段(FilterAnnotations/Pad/PackDetInputs)，两段同构、EMA/切换 hook 不变，符合 C4'/C1/C2/C3/C5/C6 与 C6 顺序。非阻断登记：头注释「契约: …C4 重采样抖动…」行未随标题行同步更新（陈旧注释，纯文档瑕疵，无语义影响）。

VERDICT(v2.0): PASS
