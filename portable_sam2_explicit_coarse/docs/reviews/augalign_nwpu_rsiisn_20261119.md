# G1 独立审核报告：RSIISN (Swin-T Cascade) NWPU 增强对齐臂（AUGALIGN v2.1 NWPU 扩展）

- 审核人：G1 独立子代理（独立执行，不采信实现者自述，全部结论以自验证据为准）
- 日期：2026-11-19
- 家族/臂：AUGALIGN-WHU-20261118 NWPU 扩展（v2.1）/ RSIISN
- 被审仓库：`/home/wangcheng/project/RSIISN`，HEAD = `0d0a1f0`（`git rev-parse HEAD` 实测 =
  0d0a1f0c300c5a3cccfd0bdf7653f796ee9eef8f），与任务指定的 v2.1 提交一致
- 被审文件：
  - 原始 config：`/home/wangcheng/project/RSIISN/configs/nwpu/rsiisn_cascade_swinT_nwpu.py`（364 行，
    **未入库**——见 §7 H1）
  - 对齐 config（0d0a1f0 唯一新增文件，36 行）：`/home/wangcheng/project/RSIISN/configs/nwpu/rsiisn_cascade_swinT_nwpu_augalign.py`
  - 自定义变换：`/home/wangcheng/project/RSIISN/rsiisn_augalign.py`（AugAlignVFlip；git log --follow 实测
    该文件自 WHU 首审 commit bbc2aa0 后零改动，与 WHU G1/R1/v2.0 已过审版本逐字同一）
- 预注册：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.0 修订 + NWPU 附则 v2.1
  （resize 表：rsiisn = 单值 (1200,800) keep_ratio，原多尺度五档主档 = test 管线同款）
- WHU 侧同款已过审：`docs/reviews/augalign_whu_rsiisn_20261118.md`（含 B1 双层 dirname 自举修复 + v2.0 复审）
- 运行环境（实测）：`/data2/wangcheng/envs/mm2/bin/python`，Python 3.9，mmdet 2.23.0 + mmcv 1.4.8 +
  torch 1.13.1+cu117。真实启动拓扑（出处 `scripts/baselines/run_rsiisn_nwpu.sh` L26/L52-53/L76）：
  mm2 python + 入口 site-packages `mmdet/.mim/tools/train.py` + **cwd=RSIISN 仓根 + 相对 config 路径 + 无 PYTHONPATH**。
  审核全部在**外置 cwd、`env -u PYTHONPATH`、外置脚本目录占据 sys.path[0]** 的敌对拓扑下实测（三种变体，见 §4）。

## 1. 审核方法

- 深对比：mmcv 1.4.8 `Config.fromfile` 双 config 全叶键扁平化 diff（`/tmp/augalign_nwpu_audit/rsiisn_diff.py`，
  外置 cwd 无 PYTHONPATH 运行）。
- 运行时验证：同拓扑构建管线/数据集；合成样本单测（单值 Resize 确定性、AugAlignVFlip 单元语义、
  mmdet2 双 RandomFlip 抵消对照）；真实 NWPU train split（520 图）400+240 样本掷币统计与像素级翻转核验。
- 源码核对（mm2 site-packages）：`mmdet/datasets/pipelines/transforms.py`（Resize.__call__ L278-313、
  `_random_scale` L177-206、RandomFlip.__call__ L423-460、`__init__(flip_ratio=None, direction='horizontal')` L363）、
  `mmcv/utils/config.py`（`{{fileDirname}}` 预定义变量替换 L108-114、临时目录导入 L187-208）、
  `loading.py`（不产生 'scale' 键）。

## 2. 深对比：非管线键零差异（§验证 1）

外置 cwd（/tmp）、无 PYTHONPATH 下双 `Config.fromfile` 全叶键扁平化（实测输出）：

- `only_in_orig = []`；`only_in_align = ['_REPO']`（config 自举副产品泄漏键，值为正确仓根
  `/home/wangcheng/project/RSIISN`，非行为键——同 WHU N4 登记）；
- 取值不同的键**恰 3 个**：`data.train.pipeline`、`train_pipeline`（顶层镜像变量，消费入口仅前者）、
  `work_dir`（augalign 新目录）——与 WHU v2.0 复审键集完全一致，NWPU 扩展未引入任何新差异键。

其余全部相等（实测 equal=True 全列）：`runner`（EpochBasedRunner **max_epochs=12**）、`lr_config`
（warmup linear 1000 iter ratio 0.001 + step[8]）、`optimizer`（AdamW 1.25e-3 + paramwise 免 decay）、
`optimizer_config`（GradientCumulative cumulative_iters=4，bs2×累积4=有效8）、`evaluation`
（interval 1 + **save_best='segm_mAP'** rule greater——选模机制与原 run 完全一致）、`checkpoint_config`、
`data.samples_per_gpu/workers_per_gpu`、`data.train.ann_file`、`data.val`、`data.test`（val 130 图兼任 test，
同一 val json）、**`test_pipeline` 逐字相等**（MultiScaleFlipAug img_scale=(1200,800) flip=False）、
`img_norm_cfg`、`model` 全树（Swin-T/FPN/GeneralizedAttention RoI pre-post/三段 CIoU head/DiceLoss mask head/
soft-nms）、`custom_imports`（mmcv.cnn）、`load_from`、`workflow`——12ep 调度、选模、数据注册全部逐键继承。

管线 stage 级对比：LoadImageFromFile/LoadAnnotations 两级 identical=True；**尾段 Normalize/Pad/
DefaultFormatBundle/Collect 四级逐字相同**（实测逐级 True）；变更恰为
`[Resize(五档 value 模式), RandomFlip(0.5 默认 horizontal)]` → `[Resize(单值 (1200,800) keep_ratio),
RandomFlip(0.5 horizontal 显式), AugAlignVFlip(0.5)]`。原 RandomFlip 省缺 direction 参数 =
mmdet2 默认 'horizontal'（transforms.py L363 实测），对齐版显式写出同值——语义同一。
C5 禁用清单项零引入。

## 3. 单值 (1200,800) Resize 语义（§验证 3）

- **源码级**：`Resize.__call__` L290 首判 `'scale' not in results`——真实管线 LoadImageFromFile/LoadAnnotations
  均不写 'scale'（loading.py grep 无该键），唯一一段 Resize 走 L292 `_random_scale`；`__init__` 将单值 tuple
  包装为 `[(1200,800)]`，`_random_scale` L196-197 `len(self.img_scale)==1` 分支直接取 `img_scale[0]`——
  **确定性分支**。L299-307 的 override 分支仅当 results 已含 'scale' 时可达（v1.x 双段场景），本单段管线不可达，
  无 `override` 参数语义正确；L301 assert（scale/scale_factor 双设）无触发路径。
- **实测（合成 827×952 图）**：5 次重复运行画布恒 (800,921,3)；期望因子
  `min(1200/952, 800/827)=0.967352 → (800,921)` 与实测 scale_factor=(0.96744,0.96735) 吻合
  （mmcv 1.4.8 imrescale 的 (max_long_edge, max_short_edge) 语义）；**Resize 全程 np.random.randint 调用数 = 0**
  （spy 实测）——确定性、不消耗随机数（掷币随机流不受影响，同 WHU v2.0 登记口径）。
- **与 test 管线同款核验**：train 对齐 Resize img_scale=(1200,800) keep_ratio == test_pipeline
  MultiScaleFlipAug img_scale=(1200,800)（深对比 test_pipeline 相等已含）——附则「主档=test 管线同款」成立。

## 4. {{fileDirname}} 双层 dirname 自举：敌对拓扑实测（§验证 3）

三种敌对拓扑（均 `env -u PYTHONPATH`、外置脚本目录占 sys.path[0]、仓根不在 sys.path）逐一实测：

| 拓扑 | config 路径 | Config.fromfile | rsiisn_augalign 来源 | 注册 |
|---|---|---|---|---|
| cwd=/tmp | 绝对路径 | 成功 | `/home/wangcheng/project/RSIISN/rsiisn_augalign.py`（真实仓根文件） | True |
| cwd=/ | 绝对路径 | 成功 | 同上 | True |
| **cwd=RSIISN 仓根 + 相对路径**（逐字复刻 run_rsiisn_nwpu.sh 启动形态） | `configs/nwpu/rsiisn_cascade_swinT_nwpu_augalign.py` | 成功 | 同上 | True |

三拓扑下 `_REPO` 均解析为 `/home/wangcheng/project/RSIISN`（双层 dirname 正确：单层会误指 configs/nwpu 的父级），
管线 9 阶段构建成功 = [LoadImageFromFile, LoadAnnotations, Resize, RandomFlip, **AugAlignVFlip**
(module=rsiisn_augalign), Normalize, Pad, DefaultFormatBundle, Collect]。机制（源码）：mmcv 1.4.8
`_substitute_predefined_vars`（config.py L108-114）在**拷贝至临时目录前**以原 config 文件目录做纯文本替换，
`__file__` 临时导入失义问题（WHU B1）被该机制规避——WHU 修复（22ee6ac 引入的双层 dirname 写法）在 NWPU
config 中逐字沿用且实测有效。

## 5. AugAlignVFlip：独立掷币 + 语义（§验证 3/4）

- **mmdet2 双 RandomFlip 陷阱对照（合成 N=300）**：`[RandomFlip(0.5,h), RandomFlip(0.5,v)]` 串联后最终图像与
  输入**逐位相同的比例 = 300/300**——门控缺陷（transforms.py L435 `if 'flip' not in results` 才掷币 +
  L447 `if 'flip_direction' not in results` 才更新方向，第二实例按旧方向重放）在 mm2 环境实测仍然成立，
  **AugAlignVFlip 的存在必要**。
- **单元语义（合成样本，强制触发分支）**：img 与 `flipud(pre)` 逐位相等 True；bbox y 镜像公式
  `y1'=H-y2, y2'=H-y1`（H=img_shape[0]）精确成立（np.allclose True）且 x 坐标不变 True；掩码与
  fresh-resize 参考的 flipud **IoU=1.0000**；不改写 `results['flip']/'flip_direction']`——保留 hflip 记录，
  训练尾段 Normalize/Pad/Bundle/Collect 不消费该元数据（Collect 键表实测仅 img/gt_bboxes/gt_labels/gt_masks）。
- **掷币独立性**：`np.random.rand() >= flip_ratio` 提前返回，与前置 RandomFlip 的 `np.random.choice` 消耗不同
  随机数流。

## 6. 真实 NWPU 数据实测（§验证 4）

真实 train split（`build_dataset(cfg.data.train)`，CocoDataset 520 图，敌对拓扑构建），spy 包装两个翻转阶段，
N=240（seed=20261119）：

- **掷币**：hflip 116/240=0.4833，vflip 106/240=0.4417；联合 {FF:76, TF:58, FT:48, TT:58}，
  h/v 独立性 χ²=3.098（df=1，99% 临界 6.63）——独立成立。
- **翻转实际发生（像素级）**：AugAlignVFlip 触发时 `img == flipud(pre)` 核验 **106/106 逐位相等**。
- **画布/resize**：img_shape 共 184 种（变长画布），**短边最大 800、长边最大 1200**（400/240 样本无一越界）——
  与 (1200,800) keep_ratio 的 (max_long_edge, max_short_edge) 语义一致（宽高比 >1.5 的 NWPU 图长边约束生效，
  近方图短边 800 生效）；scale_factor 逐图确定（234 个不同值，含 >1 的上采样档，如 val[0] 1.165——升/降采样
  均为该约定的确定性结果，与 test 管线同款）；Pad(size_divisor=32) 后 pad_shape 全部 32 整除 True（240/240）。
- val 路径：`build_dataset(cfg.data.val)` 构建成功（130 图），val[0] metas flip=False、img_shape (711,1200,3)、
  pad (736,1216,3)——test 管线（无增强）正常。

## 7. 问题分级汇总

| # | 级别 | 内容 | 处置建议 |
|---|---|---|---|
| H1 | 非阻断（仓卫生） | 原始 config `configs/nwpu/rsiisn_cascade_swinT_nwpu.py`（364 行）**未入库**（git 全分支无该文件记录，工作树未跟踪状态）——0d0a1f0 仅含对齐 config；对比 CATNet cb9fb67（原 config 同步入库）与 RSIISN 自身 WHU 实践（bbc2aa0 含原 config 入库），NWPU 基线配方出处未被版本控制钉住。本审核以工作树该文件为 `_base_` 实际解析对象完成全量对比（Config.fromfile 解析的就是它），语义审核不受影响 | **G3 发射前 commit 该文件**（或并入下次提交）；登记在案 |
| N1 | 记录项 | `_REPO` 字符串泄漏进合并 config dict（值已正确）；config 的 `sys.path.insert(0,仓根)` 被 mmcv L208 `pop(0)` 抵消后临时目录残留 sys.path[0]（同 WHU N4/R1-c 登记，无行为影响） | 无需动作 |
| N2 | 记录项 | 单值分支不消耗 RNG（v1.x 五档列表每样本 1 次 randint）——随机流口径变化属 v2.0 契约内正常现象（同 WHU v2.0-f）；'scale_idx'=0 仍写入 results，下游无消费者 | 备查 |
| N3 | 记录项 | 原始 config 头注释环境写 "mmcv-full1.7.2"，实际 mm2 环境为 mmcv 1.4.8（同 WHU N6 注释口径，原文件不修改） | 备查 |
| N4 | 记录项 | 原管线 Resize 为五档 value 模式（复制加权在 WHU 版已证）；NWPU 对齐取主档 (1200,800) 属附则明文裁量（"多尺度属 C5 禁项须替换，主档=test 管线同款"），config 注释已论证 | 结果表脚注登记 resize 口径 |

阻断问题：**无**。深对比恰为预期 3 键 + 1 泄漏键（非管线键零差异，12ep/选模/数据注册逐键继承）；
单值 (1200,800) 确定性语义（源码 + 0 次 RNG 消耗 + 公式吻合实测）；双 dirname 自举三种敌对拓扑（含逐字复刻
run 脚本的相对路径形态）全部通过；AugAlignVFlip 独立掷币 + 单元/真实数据双重验证（陷阱对照 300/300 证明其必要性，
像素级 106/106）；尾段四级逐字一致；真实 NWPU 数据路径（train 520 + val 130）跑通。

## 8. 主要证据索引（实测输出摘录）

- 深对比：`only_in_align=['_REPO'] differing=['data.train.pipeline','train_pipeline','work_dir']`；
  runner 12ep / save_best segm_mAP / test_pipeline / model 等 17 项 equal=True（全列）；
  尾段 Normalize/Pad/DefaultFormatBundle/Collect 逐级 True。
- 自举：三拓扑 `rsiisn_augalign file: /home/wangcheng/project/RSIISN/rsiisn_augalign.py`、
  `registered: True (module rsiisn_augalign)`、`_REPO: /home/wangcheng/project/RSIISN`、
  `runner: {'type':'EpochBasedRunner','max_epochs':12} | save_best: segm_mAP`。
- 单值语义：`5 repeated runs identical canvas: True (800,921,3)`；`min(1200/952,800/827)=0.967352 -> (800,921)`；
  `np.random.randint calls during Resize: 0`。
- 陷阱对照：`net identity: 300/300`；AugAlignVFlip：`img == flipud(pre): True`、bbox 镜像 True、mask IoU 1.0000。
- 真实数据：h 0.4833 / v 0.4417 / χ²=3.098 / vflip 像素核验 106/106；画布 184 种、短边≤800 长边≤1200、
  pad 全 32 整除；val 130 图构建成功（flip=False）。
- git：HEAD 0d0a1f0（1 文件 36 行新增 = 仅对齐 config）；rsiisn_augalign.py 自 bbc2aa0 零改动；
  未跟踪：`configs/nwpu/rsiisn_cascade_swinT_nwpu.py` + `__pycache__/rsiisn_augalign.cpython-39.pyc`。

VERDICT: PASS
