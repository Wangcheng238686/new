# G1 独立审核报告：AUGALIGN v2.3 / EdgeCrafter ecseg-s 两臂（WHU/NWPU）

> 审核人：G1 独立子代理（独立于实现者，全部证据自行重跑，未采信实现者自验）
> 日期：2026-11-21（R0 初审 @`1b74efe` FAIL → R1 复审 @`31dce62` FAIL → **R2 复核 @`c0df5c9` PASS，见 §13，文末 VERDICT 以 R2 为准**）　被审仓：/home/wangcheng/project/EdgeCrafter（TMLR26 官方仓 clone + AUGALIGN 提交；三次审核时工作区均干净）
> 契约依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.0（纯双翻转：C2 hflip 0.5 独立、C3 vflip 0.5 独立、C4' 多尺度整项移除、C5 禁用清单含 mosaic/mixup/光度/随机裁剪等、C6 顺序 画布→hflip→vflip）+ v2.1 NWPU 附则 + **v2.3 扩展节**（EdgeCrafter 行：对齐 = ecdetseg 默认输入（mosaic 关闭后标准 resize，即固定 640²）+ 双翻转；环境 edgecrafter py3.11+torch2.14）
> 环境：`/data2/wangcheng/envs/edgecrafter/bin/python`（python 3.11，实测可用，engine 模块导入/注册正常）
> 审核工具（均 /tmp/augalign_review/，`python -I` 执行，未写入被审仓）：test_merge.py（合并链有效值 dump）、test_registry.py（注册表+Compose 构造实证）、test_paths.py（路径转义+磁盘+标注统计）、test_fix_and_semantics2.py（修复路径+翻转语义）

## 0. diff 审计

`git show --stat 1b74efe`：仅新增 4 文件 +93 行（dataset/whu.yml、dataset/nwpu.yml、ecseg/ecseg_s_whu_augalign.yml、ecseg_s_nwpu_augalign.yml），**未修改任何既有文件**——§5"原 config 一律不修改"成立，选模/优化器/epochs=74/total_batch_size=32/EMA/AMP 等原配方键全部经原继承链保留（运行时 dump 证实）。被审 4 文件内容与提交一致。

## 1. 验证项 1：对齐语义（transforms.ops 内容 + mosaic 双保险）

**ops 覆盖机制成立**：`engine/core/yaml_utils.py::merge_dict` 对 dict 递归深合并、非 dict（含 list）叶子整体替换——augalign 的 7 项 ops 列表**整体替换**了 ecdet.yml 的 12 项基础管线。运行时 dump 两臂最终 `train_op_types` 恰为：

```
RandomHorizontalFlip → RandomVerticalFlip → Resize[640,640] → SanitizeBoundingBoxes(min_size=1)
→ ConvertPILImage(float32,scale) → Normalize(ImageNet) → ConvertBoxes(cxcywh,normalize)
```

Mosaic/RandomPhotometricDistort/RandomZoomOut/RandomIoUCrop **全部不在最终 ops**；尾段四件（sanitize/convert/normalize/convertboxes）与 ecdet.yml 原尾段逐键相同；`mosaic_epoch=0 / mosaic_prob=0.0` 双保险成立（container.py L83 `if self.mosaic_prob > 0 and ...` 恒 False，且 Mosaic op 本身已不在列表——结构上无 mosaic 路径可达）。继承的 `remove_ops`/`stop_epoch=72`（epochs=74，no_aug=2 ∈ [0,5]，reset_cfg 不改写）对新 ops 均为无害空操作。

**但发现一处 C5 违规（mixup 残留）**：增强不止在 transforms——`ecdet_s.yml` L68-70 给 `train_dataloader.collate_fn` 设 `mixup_prob: 0.75, mixup_epoch: 36`，augalign 两配置**未覆盖 collate_fn**。运行时 dump 证实最终 collate_fn mixup_prob=0.75/mixup_epoch=36 存活；`engine/data/dataloader.py::BatchImageCollateFunction.apply_mixup` L113 `random.random() < 0.75 and epoch < 36`——**前 36 个 epoch 以 p≈0.75 做 batch 内 mixup（含掩码拼接 L129-130）**。mixup 在预注册 C5 禁用清单内（v2.3 同一 v2.0 契约），此为实质增强残留，非空操作。提交说明只声称"mosaic/photometric/zoomout/IoUCrop 全移除"，漏掉 mixup。

顺序备注（非违规）：ops 中双翻转位于 Resize 之前（hflip→vflip→画布），与 C6 字面（画布→hflip→vflip）相反；固定方形 Resize 与翻转精确可交换（预注册 v2.1.1 已有六臂独立交换性实证先例 + 本审核合成复核），且与 ecdet.yml 原管线中 hflip 先于 Resize 的位置一致，予以备注接受。

## 2. 验证项 2：RandomVerticalFlip 存在性 —— 不存在（致命）

RT-DETR fork 的 transform 注册体系（`engine/data/transforms/_transforms.py` L23-32 显式注册 + `engine/core/workspace.py::GLOBAL_CONFIG`）中已注册的变换为：

```
Compose, ConvertBoxes, ConvertPILImage, EmptyTransform, Mosaic, Normalize, PadToSize,
RandomCrop, RandomHorizontalFlip, RandomIoUCrop, RandomPhotometricDistort, RandomZoomOut,
Resize, SanitizeBoundingBoxes
```

**无 RandomVerticalFlip**（全仓 grep：仅两份新 yml 出现该名，零 Python 命中；torchvision.transforms.v2 本身有该类但 fork 未注册）。`Compose.__init__`（container.py L34）经 `GLOBAL_CONFIG[name]['_pymodule']` 硬查表实例化——运行时实证：

```
RandomVerticalFlip in GLOBAL_CONFIG: False
Compose build FAILED: KeyError: '_pymodule'
```

即 dataloader 构造阶段直接崩溃，训练无法启动。按任务指令"如不存在则此臂 FAIL 需自定义"——**两臂均因此 FAIL**。

修复路径已实证（进程内注册、未动仓）：在 `_transforms.py` 加一行 `RandomVerticalFlip = register()(T.RandomVerticalFlip)`（同文件 L25 RandomHorizontalFlip 的同款写法）后，augalign 的 7 项 Compose 构造成功；torchvision v2 翻转对 BoundingBoxes/Mask tv 张量几何感知，默认 p=0.5；300 次合成试验（1024² 与 704×568 两种输入、含掩码样本）输出恒 640×640，框 y 中心呈双峰 {0.107: 145, 0.893: 155}（无 vflip/vflip 精确镜像，比率≈0.5）——语义恰为 C2/C3 独立 p=0.5。此为"需自定义（一行注册）"项，属被审仓侧代码改动，本审核不代改。

## 3. 验证项 3：数据格式与路径 —— 转义错误（致命）+ 目录结构匹配

**目录结构匹配**：fork 的 `CocoDetection`（engine/data/dataset/coco_dataset.py，继承 torchvision CocoDetection + DetDataset）期望 `img_folder`（COCO json 内 `file_name` 相对该目录）+ `ann_file`（COCO 实例分割 json，`return_masks: True` 时 polygon→mask）。whu.yml/nwpu.yml 的 type/return_masks 用法正确，实际数据布局与之相容（见下）。

**路径转义错误（两臂致命）**：YAML **plain scalar 不处理转义**，`2.1\ train` 按字面保留反斜杠。运行时实证：

```
whu  img_folder repr: '/data1/wangcheng/dataset/WHU/2.1\\ train/train'   os.path.exists → False
nwpu img_folder repr: '/data1/wangcheng/dataset/NWPU\\ VHR-10\\ dataset/positive\\ image\\ set'  → False
去反斜杠后两臂 img_folder/ann_file 全部 exists → True
```

正确写法：plain 直接写空格（`/data1/wangcheng/dataset/WHU/2.1 train/train`）或双引号字符串；`\ ` 形式双引号内反而非法（YAML 双引号无 `\ ` 转义）。即使修好转义，还会撞上 §4 的 include 顺序覆盖（路径被 coco.yml 顶掉指向 /datassd/COCO，该目录本机不存在 → FileNotFoundError），两层独立致命。

**数据与划分核实**（与预注册 §5/v2.1 对照，全部吻合）：

| 数据 | train | val | 类别 |
|---|---|---|---|
| WHU | 2943 图 / 143252 ann | 627 图 / 15926 ann | 1 类 (id=1 building) |
| NWPU | 520 图 / 3178 ann | 130 图 / 743 ann | 10 类 (id=1..10 airplane…vehicle) |

## 4. 验证项 4：__include__ 继承合并 —— 后者胜语义，dataset 前置被 coco.yml 顶掉（致命）

合并规则（yaml_utils.load_config）：`__include__` 按列表顺序深度优先加载进共享累加 dict，**后合并者覆盖先合并者的叶子值**（dict 递归、list/标量整体替换），文件自身键最后合并、优先级最高。augalign 的顺序 `[whu.yml, ecdet_s.yml, ecseg.yml]` 中，ecdet_s.yml 内部又先 include coco.yml——**coco.yml 落在 whu.yml 之后**。运行时 dump 两臂最终有效值（除 output_dir 外两臂完全一致）：

| 键 | 期望（whu/nwpu.yml 所写） | 实际生效 | 来源 |
|---|---|---|---|
| train img_folder/ann_file | WHU/NWPU 路径 | **/datassd/COCO/train2017/ + instances_train2017.json** | coco.yml 覆盖 |
| val img_folder/ann_file | WHU/NWPU 路径 | **/datassd/COCO/val2017/** | 同上 |
| num_classes | 1 / 10 | **80** | coco.yml 覆盖 |
| remap_mscoco_category | （未设，应为 False） | **True** | coco.yml 注入 |
| task | — | segmentation ✓ | ecseg.yml（后于 coco） |
| transforms.ops | 7 项对齐管线 | ✓ 生效（见 §1） | 叶子文件 |
| collate mixup | 应关 | **0.75/36 残留**（见 §1） | ecdet_s.yml |

num_classes=80 经 `ECCriterion.__share__=['num_classes']` 与 `ECTransformer.__share__`（decoder.py L412）注入分类头（`nn.Linear(hidden, num_classes)`、`nn.Embedding(num_classes+1)`）——**两臂都会建成 80 类模型**（WHU 1 类/NWPU 10 类数据下训练"能跑"但头容量/语义错误，且评测协议偏离原方法 1/10 类口径）。remap=True 下 WHU id=1→label 0、NWPU id=1..10→labels 0..9 恰好数值存活（均落在 mscoco 映射表内），但属非预期行为，应显式 False。

修复路径已实证：将 dataset yml 放到 `__include__` **最后**（ecseg.yml 之后）后运行时 dump——num_classes=1、img_folder=WHU（转义仍需另修）、task 保持 segmentation；remap 与 mixup 仍需在叶子文件显式 `remap_mscoco_category: False` 与 `collate_fn: {mixup_prob: 0.0, mixup_epoch: 0}` 覆盖。

## 5. 验证项 5：ecseg 任务类型 —— 实例分割（DETR-style mask classification）确认

ecseg.yml 及代码证实为 DETR 式实例分割而非语义分割：模型 ECSeg = ViTAdapter + HybridEncoder + ECTransformer（num_queries=300 查询解码器，mask_downsample_ratio=4）；`ECCriterion.losses=['mal','boxes','local','masks']`，`loss_masks`（criterion.py L164-213）对**匹配后逐查询掩码**做 point_sample 的 sigmoid CE（loss_mask_ce=5.0）+ dice（loss_mask_dice=5.0）——一查询二分类掩码 + 类别 logits 的 mask classification 范式；HungarianMatcher cost 含 cost_mask_ce/cost_mask_dice=5/5（联合框+掩码二分匹配）；evaluator `iou_types: ['bbox','segm']`（COCO 双指标，与预注册主/伴随指标口径一致）；无逐像素类别图/无 per-pixel CE 语义头。v2.3"EdgeCrafter=实例分割基线"定性正确。

## 6. 次要登记（不单独定罪，整改时一并处理）

1. **ViT 权重相对路径**：`weights_path: ecvits/ecseg_vitt.pth`——仓内无 ecvits/ 目录（根与 ecdetseg/ 下均无），ecvit.py L449-458 回退 torch.hub 在线下载，离线发射会失败/卡住；smoke 前需预置权重文件（本机已训练过其他臂，G2 前核对 ecseg_vitt.pth 实际位置）。
2. 翻转先于 Resize 的顺序备注（§1，交换性先例接受）。
3. whu.yml/nwpu.yml 的 `meta.task: instance_segmentation` 块为无害冗余（顶层 task 由 ecseg.yml 决定）。
4. output_dir 两臂分离正确；eval_spatial_size [640,640] 与 base 一致（reset_cfg 会把 Resize size 重写为 (640,640)，同值无副作用）。

## 7. WHU 臂结论（ecseg_s_whu_augalign.yml + dataset/whu.yml）

四项独立致命伤，任意一项即阻断启动或违反契约：
(a) RandomVerticalFlip 未注册 → Compose 构造 KeyError（§2）；
(b) 路径 `\ ` 字面反斜杠 → 数据目录不存在（§3）；
(c) include 顺序 → img_folder/ann_file 被顶成 /datassd/COCO（本机不存在）→ 数据集构造 FileNotFoundError（§4）；
(d) mixup_prob=0.75 前 36 epoch 残留 → 违反 C5（§1）。
另 num_classes=80/remap=True 语义漂移（§4）。修复清单见 §9。

VERDICT: FAIL（R0 @1b74efe；终态见 R2 §13）

## 8. NWPU 臂结论（ecseg_s_nwpu_augalign.yml + dataset/nwpu.yml）

与 WHU 臂同构的四项致命伤（RandomVerticalFlip 未注册；`\ ` 转义；coco.yml 顶掉 NWPU 路径；mixup 残留），叠加同样的 num_classes=80/remap=True 漂移（NWPU 10 类被建成 80 类头）。修复清单见 §9。

VERDICT: FAIL（R0 @1b74efe；终态见 R2 §13）

## 9. R0 整改清单（全部改动限于 4 个新文件 + 被审仓一行注册；原 config 仍不动）

1. **被审仓**（fork 侧自定义，预注册允许"各仓新增变换模块"先例）：`ecdetseg/engine/data/transforms/_transforms.py` 加 `RandomVerticalFlip = register()(T.RandomVerticalFlip)`，并在 transforms/__init__.py 导出（本审核已进程内实证充分）。**→ R1 已实施 ✓**
2. **两份 augalign yml**：`__include__` 改为 `['../ecdet/ecdet_s.yml', 'ecseg.yml', '../dataset/whu.yml'(或 nwpu)]`（dataset 最后）。**→ R1 已实施 ✓**
3. **两份 dataset yml**：路径去掉全部 `\`（plain 空格或双引号）；显式加 `remap_mscoco_category: False`。**→ 路径 ✓；remap 建议 R0 有误，见 R1 §10.4（应保持 True，且须放顶层才生效）**
4. **两份 augalign yml**：train_dataloader 下加 `collate_fn: {type: BatchImageCollateFunction, mixup_prob: 0.0, mixup_epoch: 0}`。**→ R1 实施走样：额外塞入 mosaic_prob/mosaic_epoch 两键致新阻断（§10.2）**
5. 整改后重走 G1（本报告作废重出）→ G2 smoke（短训实证双翻转触发 + 无 mosaic/mixup 路径 + exit 0），smoke 前核对 ecseg_vitt.pth 可达。

---

# R1 复审（2026-11-21，@31dce62）

> 触发：实现者声称 R0 四项阻断已修复。R1 独立复审全部证据重跑（工具：/tmp/augalign_review/test_r1_merge.py、test_r1_sim.py、test_r1_remap.py，`python -I`，未写入被审仓）。

## 10. R1 结论

### 10.0 diff 审计（1b74efe → 31dce62，5 文件 +27/−15）

`_transforms.py` 追加注册一行；两份 dataset yml 路径改双引号 + dataset 级 `remap_mscoco_category: False`；两份 augalign yml include 顺序调转（dataset 置尾）+ transforms 下 mosaic 两键**移除**、collate_fn 下加 mixup 0/0 **外加 mosaic_prob/mosaic_epoch 0/0**。未动其他文件；工作区干净。

### 10.1 四项声称修复中的三项确认修复（运行时实证）

| 项 | R1 实证 |
|---|---|
| RandomVerticalFlip 注册 | `GLOBAL_CONFIG` 可查 True；真实数据端到端 fetch 正常，WHU 样本框 y 中心 8 次呈 {0.005×4 ↔ 0.99×4}——vflip 真实触发 ≈50% |
| 路径双引号 | 两臂 train/val img_folder+ann_file 全部 `os.path.exists=True`，无字面反斜杠 |
| include 顺序（dataset 置尾） | 最终 num_classes=1/10、img_folder/ann_file=WHU/NWPU、task=segmentation、evaluator [bbox,segm]——coco.yml 覆盖问题解决 |
| mixup 归零 | collate_fn mixup_prob=0.0/mixup_epoch=0 生效（R2-sim 构造后实例属性验证） |

ops 7 项列表、尾段、policy/stop_epoch=72 继承关系与 R0 审定一致，无回归。

### 10.2 新增阻断 B1（致命，两臂）：collate_fn 塞入非法 kwargs → 构造崩溃

实现者把 mosaic_prob/mosaic_epoch 也写进 `collate_fn`，但 `BatchImageCollateFunction.__init__` 只收 mixup_prob/mixup_epoch；`workspace.create` 不做未知参数过滤（检查代码已注释），直接 `module(**kwargs)`。两臂运行时实证：

```
TypeError: BatchImageCollateFunction.__init__() got an unexpected keyword argument 'mosaic_prob'
```

train_dataloader 构造即崩，训练无法启动。修复：从 collate_fn 删这两键（只留 type + mixup_prob/mixup_epoch = 0）。

### 10.3 退化 B2：transforms 层 mosaic 双保险被移除

31dce62 把 `mosaic_epoch: 0 / mosaic_prob: 0.0` 从 `transforms` 下**删除**（移到了 collate_fn——错误位置），transforms 最终继承 ecdet_s.yml 的 **36 / 0.75**。惰性分析：ops 列表无 Mosaic 实例，`stop_epoch_forward` 的 mosaic 分支只影响 Mosaic/ZoomOut/IoUCrop 实例的跳过，三者皆不在——结构上无 mosaic 路径可达，训练语义不受影响；但预注册/任务规格要求的"transforms 层 mosaic_epoch=0/mosaic_prob=0.0 双保险"状态不复存在（参数保险归零，仅剩结构保险）。R2 修复：两键放回 `train_dataloader.dataset.transforms` 下。

### 10.4 无效修复 B3：remap 位置无效，且"若生效反而错误"——当前有效值 True 恰为正确值

- **位置无效（实证）**：`remap_mscoco_category` 是 CocoDetection 的 `__share__` 键——`create()` 用**顶层**值覆盖 dataset 级值；coco.yml 顶层 True 未被任何 include 覆盖（whu/nwpu.yml 把 False 写在 dataset 级）→ 运行时实测 `dataset.remap_mscoco_category = True`，dataset 级 False 为死键。要生效必须写 yml **顶层**。
- **若生效反而错误（实证）**：fork 的 remap=False 路径取**原始 category_id**（1-based）作 label：实测 WHU remap=False → labels=[1]，而 num_classes=1 下 DETR focal 的 no-object 索引恰为 1（`torch.full(..., self.num_classes)`），目标 one-hot 退化为全零——训练语义破坏；NWPU ids 1..10 → labels 1..10 同样越界（0..9）。postprocessor 逆映射（L81-84）与该旗标对称联动，remap=False 时预测 label 也不再 +1 映回原始 id，评测口径同样偏一。
- **当前有效 True 数值正确（实证往返一致）**：mscoco_category2label 对 ids 1..10 恰为 id−1（1→0 … 10→9，与 WHU/NWPU JSON 连续 1-based id 的 category2label 完全重合）；实测 remap=True → WHU labels=[0]、NWPU labels=[0]（首样本类）；postprocessor 逆映射 label→id+1 还原原始 id。**前提边界**：仅当数据集类别 id 为连续 1-based 且 ⊆ COCO id 表前段（WHU id=1、NWPU ids=1..10 满足）。
- **R2 修复**：删除 dataset 级两处 `remap_mscoco_category: False`（死键+错误语义），改为 yml **顶层**显式 `remap_mscoco_category: True` 并注释原因（1-based COCO 式 id 需映射为 0-based label；fork 的 False 路径按原始 id 取 label 不适用）。

### 10.5 R2 修复态可行性已实证（模拟整改，未动仓）

在进程内删除 collate 两非法键 + transforms 恢复 mosaic 0/0（保持有效 remap=True）后，两臂 `YAMLConfig → build_dataloader` 全链路成功：dataset 加载（WHU 2.1s/NWPU 0.02s）、Compose 7 ops 构造（mosaic_epoch=0/mosaic_prob=0.0）、collate mixup 0/0、真实样本 fetch 输出恒 (3,640,640)、双翻转真实触发。**R2 只需三处小改即可过审**（§11）。

## 11. R2 整改清单（最小改动，仍限 4 个 config 文件；_transforms.py 已就位）

1. 两份 augalign yml：collate_fn 删 `mosaic_prob`/`mosaic_epoch` 两键。
2. 两份 augalign yml：`transforms` 下恢复 `mosaic_epoch: 0`、`mosaic_prob: 0.0`。
3. 两份 dataset yml：删 dataset 级 `remap_mscoco_category: False`（train/val 各一），yml 顶层加 `remap_mscoco_category: True`（注释：1-based id → 0-based label 必需）。
4. 整改后走 R2 复核（预期三项全过：B1 崩溃消除、B2 双保险恢复、B3 remap 显式正确），R2 过后进 G2 smoke（真实短训：双翻转触发实证 + 无 mosaic/mixup + exit 0；smoke 前核对 ecseg_vitt.pth 可达——R0 §6-1 登记仍有效）。

## 12. R1 判定

R0 四项阻断中三项确认修复（注册/路径/include 顺序），mixup 归零意图正确但实施引入新致命错误（B1 collate TypeError，两臂 dataloader 构造即崩）；B2 双保险退化（惰性）；B3 remap 修复无效且方向反（当前有效 True 才是正确值）。整改清单见 §11（三处小改，修复态已模拟实证可跑）。

---

WHU 臂（EdgeCrafter ecseg-s @31dce62）R1 VERDICT: FAIL（已被 R2 @c0df5c9 取代，见 §13）
NWPU 臂（EdgeCrafter ecseg-s @31dce62）R1 VERDICT: FAIL（已被 R2 @c0df5c9 取代，见 §13）

---

# R2 复核（2026-11-21，@c0df5c9）

> 触发：实现者落地 §11 三处整改。R2 独立复核全部证据重跑（工具：/tmp/augalign_review/test_r2_gate.py，`python -I`，未写入被审仓）。

## 13. R2 结论

### 13.0 diff 审计（31dce62 → c0df5c9，4 文件 +10/−8）

恰为 §11 三项，无范围外改动：两份 augalign yml 的 collate_fn 删 mosaic 两键、transforms 恢复 `mosaic_epoch: 0 / mosaic_prob: 0.0`；两份 dataset yml 删 dataset 级 remap 两处、顶层加 `remap_mscoco_category: True`（附注释）。工作区干净；原 config（coco.yml/ecdet*.yml/ecseg*.yml）仍零修改。

### 13.1 三项整改运行时实证（两臂全绿）

| 整改项 | 运行时证据 |
|---|---|
| B1 collate TypeError 消除 | 合并后 collate_fn = {type, mixup_prob: 0.0, mixup_epoch: 0}；`BatchImageCollateFunction` 构造成功，实例 mixup=0.0/0、无 mosaic 属性；**两臂 train+val dataloader 全链路 BUILD OK**（R1 崩溃点消除） |
| B2 transforms 双保险恢复 | 合并值与 Compose 实例均为 mosaic_epoch=0 / mosaic_prob=0.0；policy=stop_epoch、stop_epoch=72；epoch=73（≥stop_epoch）真实 fetch 正常（remove_ops 名单内无在列 op，无副作用） |
| B3 顶层 remap=True 经 __share__ 传播 | 顶层 remap_mscoco_category=True；train ds remap=True、val ds remap=True、**postprocessor remap=True**（PostProcessor 亦 __share__ 该键，label→id+1 逆映射联动）；真实标签 0-based（WHU labels={0}） |

### 13.2 全链路复核（无回归）

两臂最终有效配置：task=segmentation、num_classes=1/10、WHU/NWPU 路径 train+val 全部 exists、train ops 恰 7 项（双翻转+Resize640+尾段四件）、val ops 三件（Resize/ConvertPILImage/Normalize，评测管线无翻转）、evaluator [bbox, segm]（沿 R1 实证未变）、mixup 0/0。真实数据端到端：输出恒 (3,640,640)；WHU 框 y 中心 10 次呈 {≈0.99×6 ↔ ≈0.01×4}——vflip 真实触发 ≈50-60%（样本量内符合 p=0.5）；NWPU 正常。增强契约终态 = **纯双翻转（C2/C3 独立 p=0.5）+ 固定 640² 画布 + 方法自有尾段；mosaic/mixup/photometric/zoomout/IoUCrop 参数与结构双重关闭**——与 v2.0/v2.3 契约一致（翻转先于画布的顺序按 v2.1.1 交换性先例备注接受，R0 §1）。

### 13.3 R2 判定与移交事项

R0→R1→R2 全部阻断项清零，无新增问题。移交 G2 smoke 的前置登记（非阻断）：
1. `ecvits/ecseg_vitt.pth` 相对路径——仓内无该文件，离线环境触发 torch.hub 在线下载回退；smoke 前须预置权重并核对加载成功日志；
2. whu.yml 顶部注释"ids 1..10"系 NWPU 注释复制（WHU 实为单类 id=1）——纯文案，不影响行为，下次动该文件时顺手修正；
3. smoke 验证要点：双翻转触发实证（增强样本落盘或翻转统计）+ 无 mosaic/mixup 路径 + 损失有限 + exit 0；选模机制沿 EdgeCrafter 原生（本仓 solver 惯例）。

---

WHU 臂（EdgeCrafter ecseg-s @c0df5c9）R2 VERDICT: PASS
NWPU 臂（EdgeCrafter ecseg-s @c0df5c9）R2 VERDICT: PASS
