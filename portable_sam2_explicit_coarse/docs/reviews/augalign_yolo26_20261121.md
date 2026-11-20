# G1 独立审核报告：AUGALIGN v2.2 / YOLO26s-seg 两臂（WHU/NWPU，--model 参数化扩展）

> 审核人：G1 独立子代理（独立于实现者与 YOLO11 侧三任审核人，全部证据自行重跑，未采信实现者自验）
> 日期：2026-11-21　仓库：/home/wangcheng/project/new（被审提交 `a1a6100a`；`git diff a1a6100a -- <script>` 为空、`git diff a1a6100a HEAD -- <script>` 为空——工作区与后续提交 e9bb83cd 均未再动被审脚本，e9bb83cd 仅改 EXP_REGISTRY 与预注册文档）
> 契约依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.0（纯双翻转 C4'）+ v2.1 NWPU 附则（yolo 行=LetterBox(640)、脚本 `--dataset` 开关）+ **v2.2 扩展节**（YOLO12-seg 无预训练权重弃用 → 换 YOLO26s-seg；实现载体="复用 YOLO11 对齐脚本（--model 参数化，管线代码零改动）"；治理=逐臂独立审核 → smoke → EXP-0078..0081）
> 参照方法论：`docs/reviews/augalign_whu_yolo11_20261118.md`（v1.x G1 + v2.0 复审）、`docs/reviews/augalign_nwpu_yolo11_20261119.md`
> 环境：ultralytics 8.4.133 @ `/data2/wangcheng/envs/cvt2`（python 3.9）

## 0. 审核范围

- 被审脚本：`portable_sam2_explicit_coarse/scripts/baselines/run_yolo11s_seg_whu1024_augalign.py`（本次改动 = `--model` 旗标参数化：WEIGHTS_DEFAULT 常量 + run_train(weights) + `--model` 参数 + name 按 weights 派生；**未修改任何被审文件**）
- 被审权重：`/home/wangcheng/project/new/yolo26s-seg.pt`（23467933 字节）
- 审核工具（均 /tmp，`/data2/wangcheng/envs/cvt2/bin/python -I` 执行）：
  `/tmp/augalign_y26_g1_ast.py`（双版本 AST 形式化回归）、`/tmp/augalign_y26_g1_weights.py`（权重结构）、
  `/tmp/augalign_y26_g1_launch.py`（发射演练，monkeypatch 捕获 model.train kwargs）、
  `/tmp/augalign_y26_g1_e2e.py`（真实双数据集构池 + nc 重映射）、`/tmp/augalign_y26_g1_flipstats.py`（合成分布复测）
- 种子：本审核 42424242+i / 98765432+i / 777(默认 rng) / 10^6+i，与实现者（200000+i）、v1.x G1（9173000/5511000+i）、v2.0 复审（6248000/13572460+i）、NWPU 审核（80219000/27182800/31415900/57721600/16180300+i）全部不相交

## 1. diff 审计（a1a6100a 恰为 --model 参数化本体，+8/−5 四段）

`git diff a1a6100a^ a1a6100a -- <script>` 全部改动（AST 级形式化核验 `/tmp/augalign_y26_g1_ast.py`，7/7 PASS）：

1. **常量段**：`WEIGHTS = '…yolo11s-seg.pt'` → 注释 + `import os as _os` + `WEIGHTS_DEFAULT = '/home/wangcheng/project/new/yolo11s-seg.pt'`（**字符串值与旧 WEIGHTS 逐字符相同**，正则核验）；
2. **run_train 签名**：追加 `weights=None` 缺省参数；
3. **run_train 体**：`YOLO(WEIGHTS)` → `YOLO(weights or WEIGHTS_DEFAULT)`；`name=` 行改三元——`weights is None` 分支保留原式 `cfg_d['name'] + ('_smoke' if smoke else '')` 逐字，else 分支 `_os.path.splitext(_os.path.basename(weights))[0] + f'_{dataset}_augalign' + ('_smoke' if smoke else '')`；
4. **main 接线**：新增 `--model`（default=None）透传 `run_train(..., weights=args.model)`。

**零漂移回归的形式化证明**：将 2/3 两处改动按 `weights=None` 语义归一化代回后，新 run_train 与 a1a6100a^ 版本**逐字节相同**（difflib 空输出）；增强管线四段 `AugAlignFlips` / `build_dataset_classes` / `build_trainer_class` / `run_verify_aug` 在两版本间**逐字节相同**（ast.get_source_segment 比对）；diff 全部 +/- 行 grep 训练键（epochs/batch/imgsz/seed/patience/优化器/17 增强超参/plots/workers/val/exist_ok/trainer），排除签名与 main 接线行后命中仅 YOLO/name 两重构行——**训练口径与增强管线零触碰**。裸名 `WEIGHTS` 残留零命中（脚本内仅 WEIGHTS_DEFAULT 定义/使用各一处）。`--model` 缺省 None → `YOLO(None or WEIGHTS_DEFAULT)` 与 `name` 原分支：**不传 --model 时 WEIGHTS/NAME/DATA 全同，行为与 YOLO11 过审版本逐位回归**。

外部引用扫描：`augalign_smoke_whu.sh` L96-97（`--mode smoke --device 0`）、`augalign_full_whu.sh` L67（`--mode train --device 0`）、`augalign_full_nwpu.sh` L84（`--mode $M --device 0 --dataset nwpu`）——均无 `--model` 耦合，缺省路径回归成立。

## 2. yolo26s-seg.pt 完整性与结构校验

**md5 与官方 assets 逐位对照（可得且通过）**：从 `github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-seg.pt` 全新下载（/tmp 隔离目录）对照——

```
91df624caffc982a5ed76f6061c01bf1  官方 v8.4.0 下载（23467933 字节）
91df624caffc982a5ed76f6061c01bf1  /home/wangcheng/project/new/yolo26s-seg.pt
```

md5 与字节数双同——**权重为官方原文件，无篡改/无损坏**（此证据强于结构校验，二者齐备）。

**结构校验**（8.4.133 加载，`/tmp/augalign_y26_g1_weights.py`）：

- 加载成功，`task=segment`，`stride=32`；官方 `model.info()`：**309 层 / 11,505,800 参数 / 37.7 GFLOPs**——与提交说明及预注册"11.5M"精确吻合；
- head 为 **Segment26**（YOLO26 世代 end-to-end 结构，含 one2many/one2one 双分支）：proto 为 Proto26（cv3 → 32 通道 = mask_dim 32；含 feat_refine/feat_fuse/semseg 新结构），**cv4 存在**且每级输出 32 mask 系数，semseg 分支末层输出 **80 通道**；
- **COCO 80 类输出头**：`model.names` 长度 80（person … toothbrush）；
- 合理性对照：yolo11s-seg 同法实测 10,113,248 参数 / 203 层（注：任务口径"11s=9.4M"系检测版 YOLO11s 官网 specs；**seg 版官方 info 即 10.1M**——26s-seg 比 11s-seg 重 +13.8%，同 s 级新世代更重的方向合理；登记口径澄清）；
- ckpt 元数据佐证官方来源：`epoch=-1`（发布权重）、`date=2025-12-02`、`version=8.3.222`、`git.origin=github.com/ultralytics/ultralytics`、构建路径 `/home/lq/codes/ultralytics`（ultralytics 维护者环境）、**`license='AGPL-3.0 (https://ultralytics.com/license)'`**（见 §6）；
- **框架兼容**：8.4.133 的 `SegmentationTrainer` docstring 官方示例即 `yolo26n-seg.pt`；`get_model` 走 `SegmentationModel(cfg, nc=data['nc']) + model.load(weights)`，无 head 类型断言——AugAlignSegTrainer（仅覆写 build_dataset，其余逐键继承）的发射链官方支持。

**nc 重映射实测**（e2e E1）：以 ckpt 内嵌 yaml 重建 `SegmentationModel(nc=1)`（WHU）/`nc=10`（NWPU）后 `intersect_dicts` 迁移——两臂均 **830/844 张量迁移**，未迁移 14 张量恰为 nc 相关 head 末层（`model.23.cv3.*.2` / `one2one_cv3.*.2` / `proto.semseg.2` 的 weight/bias，80→1/10 形变所致），backbone+mask 主干全量迁移。预训练起点有效，无第二变量。

## 3. WHU 臂：发射演练与端到端

**双开关矩阵**（`/tmp/augalign_y26_g1_launch.py`，monkeypatch `ultralytics.YOLO` 捕获 `model.train(**kwargs)`，不真训；24/24 PASS）。WHU 相关组合：

| 组合 | data | weights | name | project |
|---|---|---|---|---|
| whu / 无 --model / train | WHU yaml | yolo11s-seg.pt | yolo11s_seg_whu1024_augalign | …/whu1024_baselines/augalign/yolo11seg |
| whu / y26 / train | **WHU yaml（--dataset 驱动）** | yolo26s-seg.pt | **yolo26s-seg_whu_augalign** | 同上 project |
| whu / y26 / smoke | WHU yaml | yolo26s-seg.pt | yolo26s-seg_whu_augalign**_smoke** | 同上 |
| whu / 无 --model / smoke | WHU yaml | yolo11s-seg.pt | yolo11s_seg_whu1024_augalign_smoke | 同上 |

- 无 --model 行：weights/data/name/project 四值与 YOLO11 WHU 过审行为**逐位回归**；
- smoke 语义不变：`epochs=2`、`val=False`、name 追加 `_smoke`（与全量目录分离不覆写）；
- 17 增强键（16 标量 + multi_scale）在全部 7 组合恒为 0/False；batch=16/imgsz=640/seed=0/patience=100/workers=8/exist_ok=True 恒定；trainer 恒为逐次新建的等价 `AugAlignSegTrainer`（类源逐字节相同，§1 AST 已证）；
- **目录不冲突**：7 组合 save_dir 两两互异；y26 名称集与 y11 名称集零交集（`yolo26s-seg_whu_augalign` ≠ `yolo11s_seg_whu1024_augalign`，不覆写 y11 产物）。

**真实数据构池**（e2e，真实 `data.yaml`，stride=32）：WHU train 池 2943 张（与既往审核扫描计数一致，0 corrupt）、val 池 627；train transforms == `[LetterBox, AugAlignFlips, Format]`、val == 官方 `[LetterBox(scaleup=False), Format]`；样本 3×640×640、归一化 xywh bbox ∈ [0,1]；同 index 连续重采样 5/7 不同（增强实际触发）；`close_mosaic` 重建后管线组成不变；nc=1 重映射见 §2。

**WHU 臂判定**：DATA/dataset 双开关正确（--dataset whu 驱动 data.yaml 与 project，--model 驱动 weights 与 name）、输出目录与 yolo11 臂隔离、smoke 2ep 参数不变、nc=1 预训练起点有效。

VERDICT: PASS

## 4. NWPU 臂：发射演练与端到端

同矩阵 NWPU 组合（含路径带空格 yaml `/data1/wangcheng/dataset/NWPU VHR-10 dataset/yolo_seg/data.yaml`）：

| 组合 | data | weights | name |
|---|---|---|---|
| nwpu / 无 --model / train | NWPU yaml | yolo11s-seg.pt | yolo11s_seg_nwpu_augalign |
| nwpu / y26 / train | **NWPU yaml（含空格，check_det_dataset 解析无误）** | yolo26s-seg.pt | **yolo26s-seg_nwpu_augalign** |
| nwpu / y26 / smoke | NWPU yaml | yolo26s-seg.pt | yolo26s-seg_nwpu_augalign**_smoke** |

- 无 --model 行与 YOLO11 NWPU 过审行为（b3a1e1cf）逐位回归；smoke epochs=2/val=False/name+_smoke 不变；7 save_dir 两两互异（y26-nwpu 与 y11-nwpu 名称零交集）；
- 真实构池：train 520 / val 130（与原 run 扫描计数及 v2.1 附则一致）、nc=10 重映射 830/844（同 §2）、train/val 管线组成同 WHU、样本 3×640×640、增强触发 6/7、close_mosaic 组成不变；非方形图 LetterBox(640) pad 语义已经 NWPU yolo11 审核专项证毕（E1-E4 组），本臂管线代码逐字节未动，结论直接沿用；
- 输出落 `…/nwpu_vhr10_baselines/augalign/yolo11seg/yolo26s-seg_nwpu_augalign`（name 层隔离，不与 y11 目录冲突；project 嵌套见 §7-1 登记）。

**NWPU 臂判定**：双开关正确、目录隔离、smoke 参数不变、含空格路径全链路可达、nc=10 预训练起点有效。

VERDICT: PASS

## 5. 独立合成分布复测（纯翻转契约，import 被审脚本类）

`/tmp/augalign_y26_g1_flipstats.py`（N=3000，双种子 42424242+i / 98765432+i，5σ 容差 ±119 计数），14/14 PASS：

```
A1 四态 789/709/763/739（0.263/0.236/0.254/0.246，5σ 内≈0.25）        PASS
A2 h/v 独立性 phi=+0.0187                                          PASS
A3 画布恒 640（0 违规）                                             PASS
A4 bbox/segments 四态解析映射 + 宽高恒 400/400（0 违规）             PASS
A5 输出=纯翻转置换 bit-exact（无插值残留，v2.0 核心断言，0 违规）    PASS
B1 第二组种子 751/750/722/777（0.250/0.250/0.241/0.259）            PASS
B2-B5 同上第二组全过                                                PASS
C  强制 h/v 翻转 == 官方 RandomFlip（img/bbox/segments，600 试）     PASS
D  LetterBox(640) 方图 640²像素+bbox 恒等（200 试）                  PASS
```

依据：增强管线代码在 a1a6100a 中逐字节未动（§1 AST 证明），本复测为重证采样而非重审语义；结果与两份 YOLO11 过审报告的独立分布交叉吻合。

**verify-aug 入口实跑**：

```
$ python run_yolo11s_seg_whu1024_augalign.py --mode verify-aug
YOLO v2.0 认证: none~0.250 h~0.241 v~0.256 hv~0.253 (期望各0.25) 违规 0/3000
```

与 WHU v2.0 复审 V4、NWPU 审核 §6 记录逐位一致（run_verify_aug 字节未变 + 固定种子 200000+i，应为如此）；入口默认 verify-aug 不训练，`--mode` choices 不变，`--model` 不影响该路径。

## 6. AGPL-3.0 许可风险登记

- **直接证据**：yolo26s-seg.pt ckpt 内嵌 `license='AGPL-3.0 (https://ultralytics.com/license)'`；ultralytics 8.4.133 包文件头均为 "Ultralytics AGPL-3.0 License"。YOLO26 预训练权重与 ultralytics 训练框架同属 AGPL-3.0 体系。
- **影响评估**：本家族用法为内部学术基准对比（用官方权重微调 + 报告评测数字），学界常规做法，通常可接受；但 AGPL-3.0 为强传染许可——若论文发布训练代码/权重衍生作品，或涉及任何商业化/闭源分发路径，须先取得 ultralytics 商业许可或法律评估。**论文引用须知悉**：方法学表述引用 YOLO26（ultralytics 2025-09 旗舰，官方报告较 YOLO11 +3.7 mask AP）时应按官方要求附带 AGPL-3.0 许可声明（官方 docs 页脚要求引用 ultralytics 仓与本许可）。
- 本审核仅登记风险、不作法律裁定；EXP-0078..0081 发号与论文投稿前建议由用户/法务复核一次。

## 7. 问题分级

**阻断：无。**

**非阻断（登记，不阻碍 G2 smoke）：**
1. **y26 输出 project 嵌套**：`--model` 分支只派生 name，project 仍取 `DATA[dataset]['project']`（…/augalign/**yolo11seg**/）→ yolo26 run 落在 yolo11seg 命名空间下（save_dir=…/augalign/yolo11seg/yolo26s-seg_{ds}_augalign）。name 层隔离保证不冲突不覆写（L6 矩阵实证），训练口径零影响；若归档希望 …/augalign/yolo26seg/ 层级，可在 G3 前小改（project 按 weights 派生）或接受现状登记。
2. **边角**：`--model` 显式传 yolo11s-seg.pt 时 name=`yolo11s-seg_{ds}_augalign`（连字符变体，≠ `yolo11s_seg_{…}` 既有目录）——生成平行新目录、不覆写 y11 全量产物，无碍；使用时知悉即可。
3. **发射驱动入口**：现有 augalign_smoke_whu.sh / augalign_full_whu.sh / augalign_full_nwpu.sh 只有 yolo11 臂 case（不传 --model，缺省回归正确）；yolo26 的 G2 smoke 与全量发射需命令行显式 `--model /home/wangcheng/project/new/yolo26s-seg.pt` 或后续加 case/驱动——发射操作事项，非脚本缺陷。
4. **无"原 run"条款的解释**：YOLO26 在 WHU/NWPU 无既往 default run，§5"原 config 逐键不变"在 v2.2 解释为"沿 YOLO11 对齐臂全套口径"（100ep/bs16/imgsz640/seed0/fitness best.pt 选模）——此为 v2.2 预注册"复用 YOLO11 对齐脚本"的明示决策；论文表述 YOLO26 臂超参时应注明沿用 yolo11s-seg 配方（含 batch/调度），架构与预训练起点为仅有的差异源。残留不对称条款（Ours 含插值退化抖动）继续适用。
5. `import os as _os` 位于模块中部（非 PEP8 顶部）——风格登记。
6. docstring/脚本名仍称 "yolo11s/whu1024" 而实为双数据集双模型——命名遗留（沿 NWPU 审核登记），建议 G3 commit 时清理。
7. 参数量参照口径澄清：任务描述"11s=9.4M"为检测版 YOLO11s specs；yolo11s-**seg** 官方 info 实测 10,113,248（md5 `0a0febcb…` 与两份过审报告登记一致，权重未换）。相对合理性（26s-seg 11.51M > 11s-seg 10.11M，+13.8%）成立。
8. plots=False 沿用既往登记（G3 如需对齐原 run 产物可改回）。

## 8. 结论

diff 恰为 `--model` 参数化四段（AST 形式化证明：不传 --model 时 WEIGHTS/NAME/DATA 与 YOLO11 过审版本逐位回归，增强管线四段逐字节未动）；yolo26s-seg.pt 与官方 assets v8.4.0 md5 逐位一致且结构校验全过（11,505,800 参数 Segment26 head、mask_dim 32、COCO 80 类、stride 32、nc=1/10 重映射 830/844 恰排除 nc 末层）；发射演练双开关矩阵 24/24（data/name/weights 正确派生、7 目录两两隔离、smoke 2ep 语义不变、17 增强键恒零）；真实双数据集构池全绿；独立双种子合成复测 14/14（纯翻转四态≈0.25、置换 bit-exact、与官方 RandomFlip 逐位等价）；verify-aug 实跑 0 违规；AGPL-3.0 风险已登记。**WHU、NWPU 两臂均同意进入 v2.2 G2 smoke 门**（yolo26 臂 smoke 时显式传 --model，见 §7-3）。

WHU 臂 VERDICT: PASS（见 §3 末行）　　NWPU 臂 VERDICT: PASS（见 §4 末行）
