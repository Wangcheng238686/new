# G1 独立审核报告：InternImage-T Mask R-CNN 增强对齐双臂（AUGALIGN v2.2，WHU/NWPU）

- 审核日期：2026-11-21　审核人：G1 独立审核子代理（与实现者无关，全部证据自行采集，未采信实现者自述）
- 家族：AUGALIGN-WHU-20261118（v2.0 契约 + NWPU v2.1 附则 + **v2.2 扩展**，预注册
  `docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.2 节均已读）
- 方法论参照：`docs/reviews/augalign_whu_maskrcnn_20261118.md`（深对比/注册表实证法）与
  `docs/reviews/augalign_whu_rsiisn_20261118.md`（mmdet2 双 RandomFlip 陷阱、`{{fileDirname}}` 自举、运行时可达性判定法）
- 被审仓库：`/home/wangcheng/project/InternImage` @ 首审 **8518281a9194fef9740f6658822c4df07911b374**
  → R1 复审 **a0a42b1bf0b39eb1c345fb7ded33f34202fee256**（仅 B1 修复，见 §4）
  （remote=OpenGVLab/InternImage.git；`git show --stat 8518281` = 恰 3 个新文件共 283 行：
  WHU/NWPU 两 augalign config + `detection/internimage_augalign.py`；`git status` 仅未跟踪
  `ops_dcnv3/{build,dist,DCNv3.egg-info}` 编译产物——官方文件零改动，符合 §5"原 config 不动、对齐版新增"纪律）
- 待审文件：
  - `detection/configs/whu1024/mask_rcnn_internimage_t_fpn_1x_whu1024_augalign.py`
  - `detection/configs/nwpu/mask_rcnn_internimage_t_fpn_1x_nwpu_augalign.py`
  - `detection/internimage_augalign.py`（AugAlignVFlip，`diff` 与 RSIISN 仓已过审版**逐字节相等**，exit 0）
- 原版参照：`detection/configs/coco/mask_rcnn_internimage_t_fpn_1x_coco.py`（官方，未修改）
- 环境（实测）：`/data2/wangcheng/envs/iienv/bin/python`，Python 3.9.25、mmdet **2.28.2**（iienv
  site-packages）、mmcv-full 1.4.8（经 venv `--system-site-packages` 继承自 mm2）、torch 1.13.1+cu117、
  DCNv3 1.0（egg 于 iienv site-packages，GPU 前向/反向实测通过）
- 审核脚本：`/tmp/audit_internimage/{probe_a_bootstrap,probe_b_dataset,probe_c_semantics,probe_d_model,probe_e_diff}.py`
  （均在被审仓外；未修改被审仓库任何文件；数据集逐臂独立进程构建、用完释放）

## 0. 共用结论（两臂同构，逐项证据）

### 0.1 契约语义（v2.0：纯双翻转）——通过

**管线结构（与官方 train_pipeline 逐 stage 对比）**：对齐版 = 官方 8 项管线在 **index 4 恰插入
`{'type':'AugAlignVFlip','flip_ratio':0.5}`** 一项，其余 8 项逐字相等（顺序保持 identity 实测 True）：
`LoadImageFromFile → LoadAnnotations(with_bbox,with_mask) → Resize(img_scale=(1333,800), keep_ratio=True)
→ RandomFlip(flip_ratio=0.5)[direction=horizontal 默认，实测确认] → AugAlignVFlip(0.5) →
Normalize → Pad(size_divisor=32) → DefaultFormatBundle → Collect`。Resize 项与官方**逐字节同 dict**；
尾段 Normalize/Pad/Bundle/Collect 与官方逐字相等；val/test 管线与官方**整体相等**（实测 True）。

**mmdet2 双 RandomFlip 陷阱在 2.28.2 依旧在场（实证）**：`RandomFlip.__call__` L435 `if 'flip' not in
results` 才掷币——合成 2000 次 `[RandomFlip(0.5,h), RandomFlip(0.5,v)]` 串联，最终图像与输入**逐位相同
2000/2000**（第二个 RandomFlip 按旧方向重放，hflip 被抵消、vflip 永不触发）。规避设计必要。

**AugAlignVFlip 逐项对照 mmdet 2.28.2（源码+实测）**：
- 独立掷币 `np.random.rand() >= 0.5` 提前返回，不读写 `results['flip']/'flip_direction'`（实测输出无该键）；
- 图像 `mmcv.imflip(img, direction='vertical')` 与 RandomFlip L461-462 同 API；
- 框 vertical：`b[:,1::4]=h-b[:,3::4]; b[:,3::4]=h-b[:,1::4]`，h=`img_shape[0]`——与 2.28.2
  `RandomFlip.bbox_flip` vertical 分支（transforms.py L415-417）**逐式一致**；
- 掩码 `flip(flip_direction='vertical')`：`BitmapMasks.flip`/`PolygonMasks.flip`
  （core/mask/structures.py L290/L663）均接受该关键字且**返回新实例**（赋值语义正确，两掩码态均覆盖）；
- 强制翻转单测（对照 `RandomFlip(1.0,'vertical')` 基准，5 seed）：img 逐位相等 5/5、bbox 全等 5/5、
  BitmapMasks 逐位相等 5/5；PolygonMasks 原始坐标 y 镜像精确（3/3）。
- 分布测试（N=3000，seed 20261121，含 1024² 方形与 768×1024 非方形）：四翻转态
  {FF:764, FT:760, TF:736, TT:740}，P(h)=0.4920、P(v)=0.5000，独立性 χ²=0.789（df=3，临界 7.815@0.05）；
  bbox 对"keep_ratio 缩放+翻转态几何镜像"精确期望**最大误差 0.0 px**；img/mask shape 同步
  （方形 800×800、非方形 800×1067 均实测）。

**C5 禁用清单**：管线仅 Load/Resize/双翻转/尾段，无光度/裁剪/mosaic/mixup/copy-paste/erasing/旋转等——零引入。✔
**C1/C6**：resize 原口径 Resize(1333,800,keep_ratio) 原样（预注册 v2.2"沿 NWPU 附则原样保留原则"）；
顺序 Resize→hflip→vflip。✔

### 0.2 与官方 COCO 原版全键深对比（mmcv Config 双载入叶级扁平化：official 164 叶 vs align 174/175 叶）

- **取值不同**：`data.{train,val,test}.ann_file/img_prefix`（数据三 split，预期内）；
  `data.workers_per_gpu` 4 vs 2（**非阻断 N1**，dataloader 性能项，无训练语义）；
  `data_root`（WHU 臂惰性变量，N5）；`pretrained`/`model.backbone.init_cfg.checkpoint`
  （HF URL→本地路径，**必要偏差 N2**：本地文件 119,874,895 B 与官方
  `https://huggingface.co/OpenGVLab/InternImage/resolve/main/internimage_t_1k_224.pth` 的
  x-linked-size/content-length **逐字节同大小**，且加载实测干净，见 §0.4）；
  `model.roi_head.{bbox,mask}_head.num_classes`（80→1/10，预期内）；
  `train_pipeline`/`data.train.pipeline`（恰一插入，§0.1）。
- **仅 align 多出**：`_DET`/`_NWPU`/`classes`（自举与类名惰性变量，N5）；
  `data.{train,val,test}.classes`（预期）；`data.train.filter_empty_gt=False`（协议全量，预期）；
  `evaluation.interval=1`（默认值复述，惰性）；`work_dir`（预期）；
  `optimizer_config.type='AdamW'` + `optimizer_config.cumulative_iters=8`（**阻断 B1**，见 §0.5）。
- **其余全部逐字相等**（实测）：backbone 全树（InternImage-T：channels=64、depths=[4,4,18,4]、
  groups=[4,8,16,32]、mlp_ratio=4、drop_path_rate=0.2、core_op=DCNv3 等）、neck（FPN in[64,128,256,512]）、
  rpn/roi 两 head 及 train/test cfg 全键、**optimizer**（AdamW lr=1e-4 wd=0.05 +
  CustomLayerDecayOptimizerConstructor + paramwise num_layers=30/layer_decay_rate=1.0/depths）逐字保留、
  lr_config（合并后与官方相同：step policy + linear warmup 500/0.001 + step=[8,11]）、runner
  （EpochBasedRunner 12ep）、checkpoint_config（interval1/max3/save_last）、log_config、
  evaluation（metric=['bbox','segm']、classwise、save_best='auto' 逐字保留）、samples_per_gpu=2、
  val/test pipeline、load_from/resume_from/workflow/dist_params/custom_hooks。
- 单卡折算口径：samples_per_gpu=2 × cumulative_iters=8 = 有效 16 = 官方 8×2（数字口径成立；但累积机制
  实际不可达，见 B1）。

### 0.3 `{{fileDirname}}` 自举（敌对 cwd 实证）——通过

CWD=`/`、`env -u PYTHONPATH`、脚本目录占据 sys.path[0]（等价 `.mim/tools/train.py` 拓扑）下：
`Config.fromfile` 成功；mmcv 1.4.8 预定义变量替换正确——`_DET = dirname(dirname('{{fileDirname}}'))` =
`/home/wangcheng/project/InternImage/detection`（双层 dirname：configs/whu1024→configs→detection）；
`internimage_augalign.__file__` = 真实仓内路径；`AugAlignVFlip` 注册 True；按 `cfg.data.train.pipeline`
构建 Compose 9 级 = [Load, LoadAnn, Resize, RandomFlip, **AugAlignVFlip**, Normalize, Pad, Bundle, Collect]。
两 config 同构同过。（自举的 sys.path 插入被 mmcv 自身 pop 抵消留临时目录残迹，与 RSIISN N4 同类化妆级残留，模块已入 sys.modules 无功能影响。）

### 0.4 模型链路（双臂）——通过

- `build_detector(cfg.model)`：MaskRCNN + InternImage backbone（depths [4,4,18,4]、channels 64），
  num_classes 1（WHU）/10（NWPU）；
- 预训练加载：`model.init_weights()`（train.py 同路径）无错；`internimage_t_1k_224.pth` 为分类格式
  `{'model': 633 tensors}`，backbone 命名直映——**625/685 张量匹配、0 形状错配**；8 个 ckpt 侧多余 =
  分类头 `conv_head.*/head.*`（预期丢弃）；60 个 backbone 侧缺失 = **全部为
  `levels.N.blocks.N.gammaN`**（LayerScale γ：分类 ckpt 无 layer_scale、检测 config layer_scale=1.0
  →按初始化保留——**与官方检测配置对该 ckpt 的行为逐字同款**，非缺陷）；
- DCNv3 前向（GPU，合成 1×3×224×224）：[(1,64,56,56),(1,128,28,28),(1,256,14,14),(1,512,7,7)]，
  通道/步距全对——编译 .so 于 iienv 实测可用；
- 整模型 `forward_train`+`backward`（合成样本过完整对齐管线）：损失有限（WHU rpn_cls 0.47/cls 0.96/
  mask 0.67；NWPU 0.45/3.00/0.10），backbone 梯度范数>0（685 参数）；
- `build_optimizer`（官方 CustomLayerDecayOptimizerConstructor）：AdamW lr 1e-4，64 个参数组构建成功。

### 0.5 环境隔离登记——通过

- iienv = venv（pyvenv.cfg：`home=/data2/wangcheng/envs/mm2/bin`、
  `include-system-site-packages=true`）叠加于 mm2：sys.path 中 iienv site-packages **先于** mm2
  site-packages → mmdet 2.28.2 遮蔽 mm2 的 2.23.0，mmcv-full 1.4.8 两环境同版本（无遮蔽争议）；
- `pip list` 实测：**iienv = mmdet 2.28.2**（另 DCNv3 1.0、scipy 1.13.1 仅在 iienv），**mm2 = mmdet
  2.23.0** 不变；mm2 的 RSIISN 补丁完好（mm2 coco.py L339-340 jsonfile_prefix 修复标记在场）；
  mm2 下 RSIISN 的 `rsiisn_augalign` 注册与 augalign config 加载复验通过（管线 9 级）——**RSIISN 不受影响**。

### 0.6 阻断（双臂同源，各节判定主因；**已解除，见 §4 R1**）

**B1（阻断→已解除）：`optimizer_config = dict(_delete_=True, type='AdamW', grad_clip=None, cumulative_iters=8)`
——`type='AdamW'` 不是 HOOKS 注册表成员，标准启动路径在 runner 钩子注册即崩溃，训练无法开始。**
（下述证据针对首审 8518281；修复后状态见 §4。）

证据链（独立复现）：
1. 发射路径（config 头注释"PYTHONPATH=detection iienv python train.py 本config"）→ `detection/train.py`
   对 optimizer_config **零预处理**（grep 无），原样传入 `mmdet.apis.train_detector`；
2. mmdet 2.28.2 `apis/train.py` L185-191：非分布式（单卡）无 fp16 分支 →
   `optimizer_config = cfg.optimizer_config`（原 dict）；分布式分支亦因 `'type' in` 而落同一 dict；
3. mmcv 1.4.8 `BaseRunner.register_optimizer_hook`（base_runner.py L443-451）：
   `setdefault('type','OptimizerHook')`（type 已为 'AdamW'）→ `build_from_cfg(oc, HOOKS)`；
4. 实测（train.py 全部 import 就位：mmcv_custom/mmdet_custom/mmdet）：`HOOKS has AdamW: False` →
   **`KeyError: 'AdamW' is not in the hook registry`**；参照构建
   `GradientCumulativeOptimizerHook(grad_clip=None, cumulative_iters=8)` 成功——
   `'AdamW'` 应为笔误（从 `optimizer = dict(type='AdamW',...)` 行误抄），累积语义的正确载体即该 Hook。
5. 后果：即使侥幸不炸，`cumulative_iters` 对 OptimizerHook 系亦为未知 kwarg——预注册 v2.2
   "bs×accum 适配 48G 单卡（有效 16）"的折算**实际不可达**。

**修复方向（供实现者参考，本审核未代改）**：两 config 的 `optimizer_config` 中 `type='AdamW'` 改为
`type='GradientCumulativeOptimizerHook'`（其余键不动；本环境已验证可构建），随后按族规走 R1 复审 +
G2 smoke。**此为运行时可达性要件（RSIISN B1 同类），首审两臂据此判 FAIL；实现者已按此落地（commit
a0a42b1），R1 复审确认解除（§4），两臂改判 PASS。**

### 0.7 非阻断登记（双臂共通）

- **N1** `workers_per_gpu` 4 vs 官方 2：在"其余键集 diff 恰为预期"字面集之外；纯 dataloader 并行度，
  无训练语义影响。建议在预注册补记一行或改回 2。
- **N2** 预训练 URL→本地路径：必要偏差（离线发射）；文件大小与官方 x-linked-size 逐字节相等
  （119,874,895 B）+ 加载干净 + 60/8 缺失/多余键均为官方同款行为。登记备查。
- **N3** NWPU config 注释"WHU 339 背景图"为 WHU 臂复制残留；NWPU train 0 空图，`filter_empty_gt=False`
  惰性无害（协议全量口径两臂一致）。纯文档瑕疵。
- **N4** `evaluation.save_best='auto'` 与官方逐字一致（选模机制=原 run，治理条款满足）；mmcv 1.4.8 下
  'auto' 解析为 eval 结果**首个键**（metric=['bbox','segm'] → bbox_mAP）。预注册 v2.2 行文"mmengine
  save_best coco/segm_mAP"与实际机制（mmdet2 save_best='auto'）表述有出入，引用时以本条为准。
- **N5** 合并 config 残留惰性变量 `_DET/_NWPU/classes/data_root/img_norm_cfg/test_pipeline`：
  Runner 不消费未知顶层键，无行为影响（RSIISN N4 同类）。
- **N6** WHU/NWPU 标注经 CocoDataset 实载为 BitmapMasks（RLE）；AugAlignVFlip 的两掩码态路径均单测通过。

---

## 1. WHU-1024 臂

- 待审：`detection/configs/whu1024/mask_rcnn_internimage_t_fpn_1x_whu1024_augalign.py`
- **契约语义**：§0.1 全项通过（管线=官方 8 项 + index4 恰插 AugAlignVFlip(0.5)；Resize(1333,800,
  keep_ratio) 逐字保留；独立双翻转 0.5/0.5 + χ² 独立性通过；img/bbox/mask 同步逐位/精确）。
- **与官方差集**：§0.2——类数 1、数据三 split（2943/627/2220 对应 json/img_prefix 实存）、管线恰一插入、
  work_dir、filter_empty_gt=False、lr_config/runner/evaluation 复述合并后与官方相等；backbone/neck/
  optimizer/paramwise/grad_clip 等逐字保留；超出字面集的仅 N1(workers)/N2(pretrained 本地化)/B1。
- **数据实建**（独立进程，用后释放）：CocoDataset **len=2943**，**339 空图保留**（filter_empty_gt=False），
  CLASSES=('building',) n=1；val **627** / test **2220**；真实样本过管线 img=(3,800,800)（1024 方形
  keep_ratio 0.78125）、空图样本（idx 2942）管线通过。敌对 cwd 自举 §0.3 通过。
- **模型链路**：§0.4 全过（num_classes=1；forward_train/backward 有限损失）。
- **阻断**：§0.6 B1 在臂（`optimizer_config.type='AdamW'`）——标准启动 `PYTHONPATH=detection iienv
  python detection/train.py 本config` 在 runner 钩子注册即 `KeyError: 'AdamW' is not in the hook
  registry`，epoch 1 之前崩溃；bs2×accum8=16 折算不可达。**已于 a0a42b1 按 §4 R1 解除。**

**判定**（首审 8518281）：增强语义、单变量纪律（字面集外仅 N1/N2 两处非阻断偏差）、数据/自举/模型链路/
环境隔离全部独立验证通过；运行时可达性不成立（B1）→ FAIL。**R1 复审（a0a42b1，§4）：B1 解除、零被动，
其余要件结论沿用，改判 PASS。**

VERDICT: PASS

---

## 2. NWPU VHR-10 臂

- 待审：`detection/configs/nwpu/mask_rcnn_internimage_t_fpn_1x_nwpu_augalign.py`
- **契约语义**：§0.1 全项通过（与 WHU 臂同构；非方形图 keep_ratio 缩放下双翻转独立性/坐标精确/掩码同步
  另经 768×1024 合成复证）。
- **与官方差集**：§0.2——类数 10、数据三 split（train/val；**val 兼任 test 终评**，两 json 相同符合 v2.1
  附则）、管线恰一插入、work_dir、filter_empty_gt=False（惰性，N3）、复述键合并后与官方相等；
  backbone/neck/optimizer 逐字保留；超集仅 N1/N2/B1。
- **数据实建**（独立进程，用后释放）：CocoDataset **len=520**，**10 类 metainfo 正确**
  （airplane/ship/storage_tank/baseball_diamond/tennis_court/basketball_court/ground_track_field/
  harbor/bridge/vehicle），val **130** = test **130**；非方形 keep_ratio 实测（800×1248、800×1120，
  变长输入批内 Pad 口径与 maskrcnn NWPU 臂同款）；train 0 空图。敌对 cwd 自举 §0.3 通过。
- **模型链路**：§0.4 全过（num_classes=10；forward_train/backward 有限损失）。
- **阻断**：§0.6 B1 在臂（同源 `optimizer_config.type='AdamW'`）——同 WHU 臂，启动即崩，单卡折算不可达。
  **已于 a0a42b1 按 §4 R1 解除。**

**判定**（首审 8518281）：同 WHU 臂——语义/纪律/数据/链路/隔离全过，运行时可达性不成立（B1）→ FAIL。
**R1 复审（a0a42b1，§4）：B1 解除、零被动，其余要件结论沿用，改判 PASS。**

VERDICT: PASS

---

## 3. 汇总与后续

| 项 | WHU | NWPU |
|---|---|---|
| 契约语义（C1/C2/C3/C5/C6） | PASS | PASS |
| 官方差集（字面集内/外） | PASS（外仅 N1/N2 非阻断） | PASS（外仅 N1/N2/N3 非阻断） |
| 数据实建（2943+339 / 520+10类） | PASS | PASS |
| 敌对 cwd `{{fileDirname}}` 自举 | PASS | PASS |
| 模型链路（build/预训练/DCNv3 fwd+bwd） | PASS | PASS |
| 环境隔离（iienv 2.28.2 / mm2 2.23） | PASS | PASS |
| **运行时可达（optimizer hook）** | **PASS（R1@a0a42b1）** | **PASS（R1@a0a42b1）** |

首审（8518281）双臂 FAIL（B1）→ 实现者落地修复 → R1 复审（§4）解除 → 双臂改判 PASS。
后续：G2 smoke（短训实证增强触发 + 损失有限 + exit 0）→ EXP-0080/0081 发号。本审核未修改被审仓任何文件。

---

## 4. R1 复审记录（2026-11-21，独立复审员 ZCode 子代理——对 B1 修复重新独立验证，不采信实现者自述）

**复审对象**：InternImage commit **a0a42b1bf0b39eb1c345fb7ded33f34202fee256**（`git rev-parse HEAD` 实测；
恰为 8518281 的直接子提交，commit message 明示 B1 修复）。

**a) diff 恰为 B1 修复（git 独立核对）**：`git diff 8518281 a0a42b1` = 仅两 augalign config 各
`optimizer_config` 块（+8/−4 行：1 行注释 + `type='AdamW'`→`type='GradientCumulativeOptimizerHook'`，
`_delete_/grad_clip=None/cumulative_iters=8` 三键原样）；`internimage_augalign.py`、官方 COCO config、
`_base_` 及其余全部文件零改动；工作树与 HEAD 一致（仅原有未跟踪编译产物）。修复方向与我 §0.6 建议逐字对应。

**b) hook 构建路径独立复验（敌对 cwd：CWD=/、`env -u PYTHONPATH`、脚本目录占 sys.path[0]）**：
两 config `Config.fromfile` 成功、AugAlignVFlip 注册 True、9 级管线可构建；合并后
`optimizer_config = {'type': 'GradientCumulativeOptimizerHook', 'grad_clip': None, 'cumulative_iters': 8}`；
按 train_detector 非分布式分支 + mmcv 1.4.8 `register_optimizer_hook`（setdefault('type') 语义 + 
`build_from_cfg(HOOKS)`）逐步复刻——**双 config 均构建出 `GradientCumulativeOptimizerHook` 实例**，
`cumulative_iters=8`、`grad_clip=None`、累积状态字段 (divisible_iters, remainder_iters, initialized)
=(0,0,False)（源码 optimizer.py L112-122：OptimizerHook 子类，每 8 iter step 一次，bs2×accum8=有效 16
折算成立且与官方 8×2 等效口径一致；本模型 backbone LN、RPN/ROI 头无 BN，梯度累积无 running-stat 语义偏差）。

**c) 零被动复核**：双 config 对官方 COCO 原版的全键深对比复跑——only_in_align/value_differs 键集与首审
完全一致（`optimizer_config.type` 的值由 'AdamW' 变为 'GradientCumulativeOptimizerHook'，即 B1 修复
本身；无任何新增差异键）；lr_config（step+warmup 合并后不变）、runner 12ep、pipeline 9 级、evaluation
等均无回退。

**d) 首审其余结论沿用**：§0.1 契约语义、§0.2 差集（含 N1/N2/N3/N4/N5/N6 登记）、§0.3 自举、§0.4 模型
链路、§0.5 环境隔离的验证对象（管线/数据/模型/环境文件）在 a0a42b1 均零改动，结论直接沿用；本次仅重验
受影响链（config 解析→hook 构建→键集无被动）。

**R1 复审结论**：B1 按建议正确修复并经独立复现验证解除；无新增副作用；G1 判定门三要件（增强语义等价、
键集 diff 恰为预期、无行为副作用/运行时可达）全部满足。两臂改判 PASS。

VERDICT(WHU, R1): PASS
VERDICT(NWPU, R1): PASS
