# G1 独立审核报告：CATNet (CAT Mask R-CNN) 增强对齐臂（AUGALIGN-WHU-20261118）

- 审核人：G1 独立子代理（独立执行，不采信实现者自述，全部结论以自验证据为准）
- 日期：2026-11-18
- 家族/臂：AUGALIGN-WHU-20261118 / #7 CATNet
- 被审仓库：`/home/wangcheng/project/CATNet`，HEAD = `ca100f9`（"AUGALIGN-WHU-20261118: CATNet aligned config ... + original WHU config under version control"，新增 2 文件：`configs/whu/cat_mask_rcnn_r50_3x_whu1024.py` 121 行 + `configs/whu/cat_cat..._augalign.py` 36 行，无其他改动）
- 被审文件：
  - 原始 config（不动）：`/home/wangcheng/project/CATNet/configs/whu/cat_mask_rcnn_r50_3x_whu1024.py`
  - 对齐 config：`/home/wangcheng/project/CATNet/configs/whu/cat_mask_rcnn_r50_3x_whu1024_augalign.py`
- 预注册契约：`/home/wangcheng/project/new/portable_sam2_explicit_coarse/docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（含 v1.1/v1.2/v1.3 修订；本臂受 C1-C6 与 v1.2 的 C4 真实语义约束，v1.3 仅涉 YOLO 臂）
- 运行环境（实测）：`/data2/wangcheng/envs/cvt2/bin/python`，mmdet 3.3.0（site-packages）+ mmcv 2.1.0 + mmengine 0.10.7 + torch 2.8.0+cu128。CATNet 为插件式仓：真实运行入口为 site-packages `mmdet/.mim/tools/train.py`、cwd=CATNet 仓根、`PYTHONPATH=/home/wangcheng/project/CATNet`（出处：`scripts/baselines/run_catnet_whu1024.sh` L27/L74-75）。审核实测复现该上下文，且确认 `sys.path` 中无 `/home/wangcheng/project/mmdetection`。
- 审核中未修改被审仓库任何文件；本报告为唯一产出文件。

## 1. 审核方法与实测命令

- 配置深对比：mmengine `Config.fromfile` 加载原/对齐两 config，递归展平全部叶键逐一 diff（实测脚本 `/tmp/augalign_audit_catnet/audit_test.py`，报告归档后保留路径）。
- 运行时构建与语义实测：同脚本在真实上下文（PYTHONPATH=CATNet、default_scope='mmdet'、导入 custom_imports `models`/`datasets`）下构建对齐 train_pipeline，注入探针，跑 4000 次合成样本（1024² 图 + HorizontalBoxes + BitmapMasks）统计门控分布、净尺度恒等、掩码同步性；另做含 PackDetInputs 的端到端打包测试与原管线 no-op 测试。
- 源码核对：mmcv 2.1.0 `transforms/processing.py`（Resize / RandomChoiceResize / RandomFlip）、`transforms/wrappers.py`（RandomApply）、mmdet 3.3.0 `datasets/transforms/transforms.py`（Resize / RandomFlip 子类）、`mmengine/registry/registry.py`（scope 解析）。

## 2. 逐项检查结果

### 2.1 语义等价 C2/C3/C4（含 C1/C5/C6）

**C2/C3 双 RandomFlip 独立掷币 —— 源码级 + 实测均确认。**
- 源码（mmcv 2.1.0 `processing.py` L1295-1318，mmdet 的 RandomFlip 子类 `transforms.py:496` 继承同一逻辑）：`direction` 为字符串、`prob` 为 float 时，`direction_list=[direction, None]`、`prob_list=[prob, 1-prob]`，`np.random.choice(direction_list, p=prob_list)` 单次掷币。config 中两个独立 `RandomFlip` 实例（stage4 水平 / stage5 垂直）各自调用各自的 `np.random.choice` → 消耗独立随机数 → 掷币独立。
- 实测（4000 样本，seed=20261118）：hflip 1990/4000=0.4975，vflip 2024/4000=0.5060；联合 h∧v 979/4000=0.2447，按边际独立期望 0.2517，偏差 ≈2.0 sd（二项 sd≈13.7 计数）——与独立掷币一致，无关联迹象。

**C4 重采样抖动（v1.2 真实语义）—— 实测确认坐标净恒等 + 插值退化。**
- 结构实测：`RandomApply(prob=0.5)`（mmcv `wrappers.py` L604-643，`@cache_randomness` 的 `np.random.rand() < prob`，逐样本独立掷币）内嵌 `RandomChoiceResize(scales=[(896,896),(960,960),(1024,1024),(1088,1088),(1152,1152)], keep_ratio=True)`（五档与契约逐字一致；原生空间抖动，5 档均以正方形元组给出，方形输入上 keep_ratio=精确缩放）。触发分布实测 2023/4000=0.5058；档位分布 {442,374,402,406,399}（均匀）。随后无条件 `Resize(scale=(1024,1024), keep_ratio=False)` 回画布（C1）。
- 净效应实测：触发抖动且未翻转的 502 个样本，bbox 最大坐标误差 **0.0001 px**（缩去又缩回=净恒等）；图像像素平均绝对差 **30.3**（双线性往返退化真实发生）；掩码面积比 1.0000（NEAREST 往返，本文合成用矩形掩码边界恰对齐；一般形状表现为边界量化）。
- 插值路径源码核对：mmdet `Resize` 默认 `interpolation='bilinear'` 用于图像；掩码走 `BitmapMasks.rescale/resize`（NEAREST）；框线性缩放 —— 与 C4"图 INTER_LINEAR、掩码 NEAREST、框线性"一致。
- 未触发抖动（且未翻转）的样本输出与输入**逐位相同**——末位画布 Resize 在同尺寸上是精确恒等，不给未触发样本添加任何额外退化（与 Ours 实现语义一致：1024² 档抖动本身亦为恒等）。

**C1 画布 = 原 run 输入分辨率 1024²**：末位 `Resize((1024,1024), keep_ratio=False)` ✓（实测全程输出 1024×1024，4000/4000）。

**C5 禁用清单**：对齐块仅含 Load/RandomApply(jitter)/Resize/RandomFlip(h)/RandomFlip(v)/Pack，无任何光度/HSV/裁剪/mosaic/mixup/copy-paste/erasing/旋转/平移/剪切/透视/BGR/autoaugment 项 ✓；原三向翻转（含对角）整体移除 ✓。

**C6 顺序**：抖动 → 回缩画布 → hflip → vflip，与 Ours 实现同序 ✓（config 阶段序 + 实测构建的阶段列表一致）。

**翻转的掩码路径（mmdet3 特有）**：mmcv/mmdet `RandomFlip` 本身只翻 img/bbox/seg，实例掩码由 `PackDetInputs` 按 `flip`/`flip_direction` 标志翻转。端到端实测（强制 prob=1.0）：打包掩码 (3,1024,1024)，与解析期望 `fliplr(原掩码)` 的 IoU=0.9922（残差=抖动重采样边界量化）✓。

### 2.2 单变量纪律（深对比）

`Config.fromfile` 递归全键 diff，原 vs 对齐**恰好 4 个叶键差异**：
1. `train_pipeline`（增强块替换，预期内）；
2. `train_dataloader.dataset.pipeline`（同一对象注入，预期内）；
3. `augalign_scales`（对齐 config 顶层辅助变量，Runner 忽略的额外键，无害）；
4. `work_dir`（augalign 专用新目录，运行隔离所需，非训练行为变量）。

其余全部叶键**逐键相同**（实测打印）：`train_cfg` 36ep / val_interval 1；`param_scheduler` LinearLR(warmup 500 it) + MultiStepLR milestones[28,34]；优化器 SGD lr=0.01 momentum=0.9 wd=1e-4 + `accumulative_counts=2`（bs4×累积2=有效8）；`auto_scale_lr.enable=False`；`default_hooks.checkpoint.save_best='coco/segm_mAP'`（rule greater, save_last, max_keep 5）——选模机制与原 run 完全一致；val/test dataloader、两 evaluator、`test_pipeline` 完全相同（equal=True）；数据划分（train.json/validation.json/test.json，train 2943 不开 filter_empty_gt / val 627 选模 / test 2220 终评）、metainfo、model、`default_scope='mmdet'`、custom_imports 全部不变。增强侧唯一行为差异 = 移除三向翻转(0.75, h/v/d) → A 系五元组，符合契约（对角翻转移除属预期内差异）。

附注（事实澄清，非问题）：mmcv 语义下原 config 的 `RandomFlip(prob=0.75, direction=[h,v,d])` 为**单次掷币 p=0.75 + 方向均匀**，即总体翻转率 0.75、每方向边际 0.25（实测 {944,980,1074,1002}/4000）。任务描述中"各 p=0.75"为口径 shorthand；原 config 未被改动，已发布数字不受影响。

### 2.3 运行时可达性（插件仓真实上下文实测）

在 `PYTHONPATH=/home/wangcheng/project/CATNet`、site-packages mmdet 3.3.0 / mmcv 2.1.0、`init_default_scope('mmdet')` 且导入 CATNet custom_imports（models: DenseFPN/HierarchicalRoIExtractor/SCP；datasets: DIOR/HRSID/iSAID/VHR）后，用与 CocoDataset 相同的 mmengine `Compose` 构建对齐 train_pipeline，**构建成功**，逐阶段类归属：

| 阶段 | 解析结果 |
|---|---|
| LoadImageFromFile | mmcv.transforms.loading |
| LoadAnnotations | mmdet.datasets.transforms.loading |
| RandomApply(prob=0.5) | mmcv.transforms.wrappers（经 mmdet 注册表父链 mmengine 根解析） |
| └ RandomChoiceResize | mmcv.transforms.processing |
| &nbsp;&nbsp;└ 内层 'Resize' | **mmdet.datasets.transforms.transforms.Resize（掩码感知）** |
| Resize((1024,1024), keep_ratio=False) | mmdet Resize |
| RandomFlip(h) / RandomFlip(v) | mmdet RandomFlip（mmcv 子类） |
| PackDetInputs | mmdet formatting |

关键机制（本审核发现的最重要风险点，已排除）：`RandomChoiceResize`（mmcv）在 `__init__` 中用 mmengine 根注册表 `TRANSFORMS.build({'type':'Resize',...})` 构建内层 Resize——若解析到 mmcv 的 Resize（不处理 `gt_masks`），抖动腿将出现"图/框缩放、掩码不动"的错位。实测证明：在 default_scope='mmdet' 激活时，mmengine 的 scope 切换（`registry.py` L280-306：root `_search_child('mmdet')`）把内层 'Resize' 解析为 **mmdet.Resize**（注册表遮蔽），掩码随图同步缩放（4000 样本中全部触发样本掩码形状与图像形状逐档锁定，实测 5/5 抽样 (1152,1152)/(1024,1024)/(960,960)/(896,896) 全同步）。该行为依赖 mmdet DefaultScope 处于激活态——真实训练入口（mmdet .mim tools/train.py，Runner 流程）满足此条件。

### 2.4 CATNet 特查

- **attention 模块输入尺寸敏感性**：`models/dfpn.py` DenseFPN——注意力系数为逐层级标量参数（`nn.Parameter(torch.ones(i))`，非逐位置），路径内 `F.interpolate(..., size=laterals[i].shape[2:])` 与 `F.adaptive_max_pool2d(..., laterals[i].shape[2:])` 全部以当前特征尺寸为目标 → 尺寸无关；`models/scp.py` ContextAggregation——1×1 卷积 + 全局 softmax（HW 维 matmul）→ 尺寸无关；`models/hroie.py` HierarchicalRoIExtractor——RoIAlign 固定 output_size + 1×1 att 卷积 → 尺寸无关。且对齐管线末位恒回 1024²（实测 4000/4000），模型看到的输入尺寸分布与原 run（恒 1024²）相同，无副作用。`pad_size_divisor=64` 整除 1024，无 padding 差异。
- **原 Resize no-op**：原 config `Resize((1024,1024), keep_ratio=True)` 在 1024² 输入上实测**逐位恒等**（imrescale 尺寸不变时直接返回原图，scale_factor=(1.0,1.0)）——"原 run 输入=原生 1024"的注释成立。
- **对齐版末位 `keep_ratio=False` 等价性**：同尺寸 (1024→1024) imresize 为精确恒等（未触发抖动样本逐位相同实测），触发抖动样本则完成回缩（净坐标恒等已证）。故 keep_ratio True/False 在此方形场景无行为差异，keep_ratio=False 是更明确的"回画布"表达，符合契约写法。

### 2.5 仓内其他改动登记

- `git status --porcelain=v1 --untracked-files=all`：仅 1 个未跟踪文件 `configs/nwpu/cat_mask_rcnn_r50_3x_nwpu.py`（NWPU VHR-10 战役的原始配方 config：三向翻转 0.75 作者配方，非 augalign 家族成员；对应 `scripts/baselines/run_catnet_nwpu.sh`）。工作树相对 ca100f9 无任何已跟踪文件修改。
- ca100f9 提交本身 = 恰好新增 2 个 WHU config（157 行），无夹带。

### 2.6 预注册文档分类笔误（文档级不一致登记）

预注册 §4 表第 7 行与 §7 "mmdet2 ×2（#7-8）：各仓新增一个小变换模块（AugAlignScaleJitter）..." 把 CATNet 归为 mmdet2、要求自定义变换模块；§8 风险表亦有"mmdet2 两仓环境隔离（cvt2 vs mm2）"。**实测事实**：CATNet 是 mmengine/mmdet3 风格插件仓（config 用 train_dataloader/PackDetInputs/CocoMetric；`mmdet.registry.MODELS` 注册；真实运行栈 = cvt2 site-packages mmdet 3.3.0 + mmcv 2.1.0；仓内无 train.py，经 mmdet .mim tools 启动）。因此实现走**纯 config 路线**是正确路线，且与预注册 §7 自己的 mmdet3 模板逐字同构（同 RandomApply/RandomChoiceResize/Resize/双 RandomFlip 块，仅 C=1024）。契约本体（§3 C1-C6、§5 不变项）被完整满足；偏差仅存在于预注册文档对 CATNet 框架栈的错误分类（"mmdet2"+自定义模块路线），不构成协议偏离。**判级：非阻断**（建议在预注册文档追加勘误行：#7 CATNet 实为 mmdet3 插件仓，纯 config 路线；§7/§8 的 mmdet2 表述仅适用于 RSIISN）。v1.3 修订仅涉 YOLO 臂，本臂 config 注释引用 v1.2 与此一致，无冲突。

## 3. 问题分级汇总

| # | 级别 | 内容 | 处置建议 |
|---|---|---|---|
| 1 | 非阻断（文档） | 预注册 §4/§7/§8 将 CATNet 误标为 mmdet2/自定义模块路线；实际为 mmdet3 插件仓，纯 config 实现与 §7 mmdet3 模板逐字同构、契约语义完整 | 预注册追加勘误行 |
| 2 | 非阻断（仓卫生） | 未跟踪文件 `configs/nwpu/cat_mask_rcnn_r50_3x_nwpu.py`（NWPU 战役，非本家族） | 由 NWPU 战役自行 commit 或移除；登记在案 |
| 3 | 记录项 | 原 config 三向翻转的 mmcv 实际语义 = 单币 0.75 + 方向均匀（每方向边际 0.25），与任务描述"各 p=0.75"口径差异仅为表述 | 无需动作（原 config 未动） |
| 4 | 记录项 | RandomChoiceResize 内层 Resize 的 mmdet 解析依赖 default_scope='mmdet' 激活（真实 Runner 上下文满足；已实测） | 无需动作；如未来脱离 Runner 使用该管线需保持 scope 初始化 |

阻断问题：**无**。增强语义等价（C1-C6 逐条实证）、单变量纪律（全键 diff 恰为预期 4 键）、运行时可达（真实插件仓上下文实测构建 + 4000 样本功能验证）、CATNet 特查（attention 尺寸无关 + 画布恒 1024² + no-op/恒等实证）全部通过。

## 4. 主要证据索引（实测输出摘录）

- 环境：mmdet 3.3.0 `/data2/wangcheng/envs/cvt2/lib/python3.9/site-packages/mmdet/__init__.py`，mmcv 2.1.0，sys.path 无 mmdetection 仓。
- 深对比：`total differing leaf keys: 4`（train_pipeline / train_dataloader.dataset.pipeline / augalign_scales / work_dir）；test_pipeline、val/test dataloader equal=True。
- 门控：jitter 0.5058 / hflip 0.4975 / vflip 0.5060 / h∧v 0.2447（独立期望 0.2517，≈2.0 sd 内）；档位 {442,374,402,406,399}/2023。
- 净恒等：bbox max err 0.0001px；mean|Δpix|=30.34（退化真实）；无事件样本逐位相同。
- 掩码同步：触发样本 5/5 img/mask 形状逐档锁定；打包端到端 IoU=0.9922。
- 内层 Resize 解析：`RCR inner Resize: mmdet.datasets.transforms.transforms Resize`。
- 原 no-op：`bit-exact no-op: True, scale_factor (1.0,1.0)`；原三向翻转边际 {h:944, v:980, d:1074, none:1002}/4000。
- git：HEAD ca100f9（2 文件 157 行新增）；未跟踪仅 `configs/nwpu/cat_mask_rcnn_r50_3x_nwpu.py`。

VERDICT: PASS

## 5. v2.0 复审记录（2026-11-18，独立复审员 ZCode 子代理——对契约变更重新独立验证，不采信实现者自述）

**复审依据**：预注册 v2.0 段（C4' = 多尺度/重采样抖动整项移除，对齐管线 = [Resize 到画布] + hflip0.5 + vflip0.5 + 方法尾段；C1/C2/C3/C5/C6 不变，v1.x G1 对这些条款结论沿用）。**复审对象 = CATNet commit 2de55a6**（`git rev-parse HEAD` 实测 = 2de55a6d90dd9db80afd79a9a70d1efc1863eaf0）。按 CATNet 真实栈（mmengine/mmcv2、cvt2 site-packages mmdet 3.3.0 插件仓）口径审，v1.x §2.6 预注册分类勘误维持。

**a) diff 恰为抖动移除（git 独立核对）**：
- `git show 2de55a6 --stat` = 仅 `configs/whu/cat_mask_rcnn_r50_3x_whu1024_augalign.py` 1 文件（2+/13-）；`git diff --name-only ca100f9 2de55a6` = 仅该文件。
- 变更 = 删顶层辅助变量 `augalign_scales` + 删 `RandomApply(prob=0.5)[RandomChoiceResize(五档)]` 块；`Resize((1024,1024), keep_ratio=False)` / 双 `RandomFlip(0.5)` / `PackDetInputs` 逐字未动。

**b) 深对比（插件仓上下文，PYTHONPATH=/home/wangcheng/project/CATNet + cvt2 python）**：双 `Config.fromfile` 全键扁平化：only_in_align=[]、only_in_orig=[]、取值不同 = `['train_pipeline', 'train_dataloader.dataset.pipeline', 'work_dir']` **恰 3 键**（v1.x 4 键中的 `augalign_scales` 随抖动块一并消失）；model / param_scheduler / optim_wrapper / default_hooks / train_cfg / val & test dataloader / test_pipeline 全部 equal=True（实测）。管线内 stage 级：Load 两级与 PackDetInputs 逐字相同。

**c) 插件仓上下文解析 + 管线构建**：`init_default_scope('mmdet')` + `import models, datasets`（CATNet custom_imports）成功，mmdet 3.3.0 解析自 site-packages；`Compose(cfg.train_pipeline)` 构建 6 级 = [LoadImageFromFile(mmcv), LoadAnnotations(mmdet), Resize(mmdet, scale=(1024,1024), keep_ratio=False), RandomFlip(mmdet, 0.5, horizontal), RandomFlip(mmdet, 0.5, vertical), PackDetInputs(mmdet)]；**RandomApply/RandomChoiceResize present=False（实测）**。

**d) 真实数据抽验（自写等价采集器 `/tmp/augalign_review_v2/catnet_probe.py`，真实 train.json 2943 样本，N=200，spy 记录双 RandomFlip 掷币）**：画布 img_shape {(1024,1024):200}；scale_factor {(1.0,1.0):200}（1024→1024 同尺寸为精确恒等，v1.x 已证逐位 no-op）；打包张量恒 1024×1024；四态 {FF:51, FT:57, TF:48, TT:44}，h/v 独立 χ²=0.487（df=1，99% 临界 6.63）。

**e) 登记项（均非阻断）**：对齐 config 头注释 L7-8 仍残留 v1.x C4 抖动描述文案（头行 L4 已标"v2.0 纯双翻转(C4 抖动已按用户决策移除)"）——注释口径不一致，无行为影响，登记备查；未跟踪 `configs/nwpu/cat_mask_rcnn_r50_3x_nwpu.py` 维持 v1.x 登记；工作树无已跟踪文件修改。

**判定**：v2.0 变更恰为 RandomApply 抖动块移除（diff 逐行核对）；非管线键零差异（恰 3 键且集合为预期子集收缩）；插件仓上下文解析+管线构建通过；画布/scale_factor 恒定与双翻转独立性真实数据验证通过。C1/C2/C3/C5/C6 沿用 v1.x G1 结论且本次复核确认未受变更影响。

VERDICT(v2.0): PASS
