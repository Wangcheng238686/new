# G1 独立审核报告：MS R-CNN 增强对齐臂（AUGALIGN-WHU-20261118 #2）

- 审核人：G1 独立审核子代理（独立执行，未采信实现者自述，全部结论以自跑命令/自读源码为准）
- 日期：2026-11-18
- 预注册契约：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（v1.1/v1.2/v1.3 修订后口径；本臂涉及 C1-C6）
- 被审仓库：`/home/wangcheng/project/mmdetection` @ commit **ee43aab475ef29a678691c27e0fdc3fc22a20534**
  （"AUGALIGN-WHU-20261118: 5 aligned configs ... only diff vs originals = aug block + work_dir"）
- 被审文件：
  - 原始（不动）：`configs/whu1024/ms-rcnn_r50-caffe_fpn_1x_whu1024.py`
  - 对齐（新建）：`configs/whu1024/ms-rcnn_r50-caffe_fpn_1x_whu1024_augalign.py`
  - 两文件均已随 ee43aab 提交，`git status` 干净（仅无关 untracked `configs/nwpu/`）
- 环境：`/data2/wangcheng/envs/cvt2/bin/python`；mmengine 0.10.7 / mmcv 2.1.0 / mmdet 3.3.0。
  运行时 mmdet 取仓库路径（`sys.path.insert(0, '/home/wangcheng/project/mmdetection')`）；已核实仓库
  `mmdet/datasets/transforms/transforms.py` 与 site-packages 副本 **逐字节一致**（`diff -q` 通过），两套 mmdet 无歧义。
- 审核脚本：`/tmp/g1_audit/{augalign_msrcnn_audit.py,debug_flip.py,debug_5f*.py,e2e_dataset.py,check_json.py}`
  （均在被审仓库之外；本审核未修改被审仓库任何文件）

---

## 1. 继承链与替换对象的确认

原始臂继承链：`whu1024/ms-rcnn…` → `ms_rcnn/ms-rcnn_r50-caffe_fpn_1x_coco.py` →
`mask_rcnn/mask-rcnn_r50-caffe_fpn_1x_coco.py` → `{models/ms-rcnn_r50-caffe-fpn, datasets/coco_instance,
schedules/schedule_1x, default_runtime}`。

用 mmengine `Config.fromfile` 合并后打印原始 `train_dataloader.dataset.pipeline`（实证输出）：

```
{'type': 'LoadImageFromFile', 'backend_args': None}
{'type': 'LoadAnnotations', 'with_bbox': True, 'with_mask': True}
{'type': 'Resize', 'scale': (1333, 800), 'keep_ratio': True}
{'type': 'RandomFlip', 'prob': 0.5}            # direction 缺省 = 'horizontal'
{'type': 'PackDetInputs'}
```

对齐臂以 `train_dataloader = dict(dataset=dict(pipeline=train_pipeline))` 覆盖之，合并后 pipeline 为：
`LoadImageFromFile → LoadAnnotations → RandomApply(0.5,[RandomChoiceResize(5档,keep_ratio)]) →
Resize((800,800),keep_ratio=False) → RandomFlip(0.5,horizontal) → RandomFlip(0.5,vertical) → PackDetInputs`。
**MS R-CNN 原管线与 Mask R-CNN 家族共用 coco_instance 标准管线，无 MS R-CNN 专属管线步骤**（模型侧差异见 §7）。

## 2. 语义等价：C2/C3 两次独立翻转

源码（mmcv 2.1.0 `transforms/processing.py` L1296-1311）：`RandomFlip._choose_direction` 带
`@cache_randomness`，对单字符串 direction 走
`np.random.choice([direction, None], p=[0.5, 0.5])`——**prob=0.5 全额作用于该单一方向**（不是 docstring 里
list-direction 的 0.25 拆分模式）。`cache_randomness`（mmcv `transforms/utils.py`）仅在
`cache_random_params` 上下文内缓存；常规数据集调用下**每次 transform 重新掷币**。两个 RandomFlip 是两个
独立实例、各掷一次（同一全局 RNG 流的顺序独立抽样）。

实证（脚本 §5f，seed=2024，N=4000，1024² 合成图+双实例掩码）：

```
joint (hflip,vflip) histogram: [[1003, 993], [1026, 978]]   (期望各 ~1000)
chi-square = 1.22  (df=3, 99% 临界 11.34)  → 独立 0.5/0.5 不可拒绝
img/mask 状态不一致次数: 0/4000；bbox 与翻转状态一致: True
```

两处 RandomFlip 在 `default_scope='mmdet'` 下均解析为 **mmdet 子类** `mmdet/datasets/transforms/transforms.py
RandomFlip(MMCV_RandomFlip)`（构建实证见 §5），其 `_flip` 对 img/bbox/**gt_masks**/seg 一致翻转
（mmcv 基类不翻实例掩码，mmdet 子类补齐）——4000 次零错位即证。

**结论：C2/C3 精确实现，两次掷币独立。**

## 3. 语义等价：C4 重采样抖动（v1.2 真实语义）

块结构逐字核对：`RandomApply(prob=0.5, [RandomChoiceResize(scales=[(896,896),(960,960),(1024,1024),
(1088,1088),(1152,1152)], keep_ratio=True)])` → **无条件** `Resize(scale=(800,800), keep_ratio=False)`。

- 触发语义：mmcv `wrappers.py` RandomApply，`np.random.rand() < 0.5` 闸门，未触发原样透传（不返回 None）。
- 选档：mmcv `RandomChoiceResize._random_select`，`np.random.randint(5)` 均匀五档，keep_ratio=True →
  在**原生 1024 空间**做 `imrescale`（方形图+方形档 → 因子恰为 S/1024）。
- 图像插值：两个 Resize 实例 `interpolation='bilinear'`（构建实证打印）。
- 掩码插值：运行时内层 Resize 解析为 **mmdet Resize**（见 §5），`_resize_masks` keep_ratio 分支调用
  `BitmapMasks.rescale`（`mmdet/structures/mask/structures.py` L298，`interpolation='nearest'`）；外层
  keep_ratio=False 分支 `BitmapMasks.resize(img_shape)` 同为 nearest。
- 坐标：框经 S/1024 与 800/S 两段线性缩放，净因子 0.78125。

实证（脚本 §5a/5b/5d/5e）：

```
[5a] 触发率 0.5055 (N=4000)；档位直方 [896,960,1024,1088,1152]=[388,403,400,422,409] 均匀
[5b] 抖动触发后中间态: img (960,960,3)，mask 960×960（掩码确实参与中间重采样），
     掩码值仍为 {0,1}（nearest 而非 bilinear），中间掩码 ≠ 原掩码（量化发生）
[5d] 抖动(S≠1024)→800 画布后: bbox 相对 x*0.78125 最大误差 0.0（坐标净恒等）；
     掩码 == NEAREST 往返 1024→S→800 的参考结果: True；
     掩码 == 单步 1024→800 nearest: False   ← 往返量化语义（非单步）成立
[5e] 图像 bilinear 往返 1024→S→800 ≠ 直缩 1024→800（mean|Δ|=4.28）→ 插值退化真实存在
```

**结论：C4 五档/keep_ratio/原生空间/无条件回缩/图像 bilinear/掩码 nearest 往返/坐标净恒等，全部与契约 v1.2 逐项一致。**

## 4. C5 禁用清单与 C6 顺序

- C5：对齐管线仅含 Load/LoadAnn/抖动块/回缩/两翻转/Pack，无任何光度、裁剪、mosaic、mixup、copy-paste、
  erasing、旋转/平移/剪切/透视、BGR、autoaugment 项（管线全列表实证如 §1）。原管线本就无这些项，替换不引入。
- C6：管线顺序为 抖动 → 回缩画布 → hflip → vflip，与契约及 Ours 实现同序。

## 5. 运行时可达（含注册表解析实证）

- config 层：合并后 `train_dataloader.dataset.pipeline` 即对齐块（mmengine dict 递归合并、list 整体替换），
  其余 dataset 键（type/data_root/ann_file/data_prefix/metainfo/filter_cfg=None/backend_args）与原 config
  逐键相等（实证 §3b）；val/test 管线未动（`==` 判等通过，仍为 Resize(1333,800) 测试管线）。
- 注册表层（关键）：`RandomApply`/`RandomChoiceResize` 仅注册于 mmengine 根注册表；`RandomChoiceResize.__init__`
  内部 `TRANSFORMS.build({'type':'Resize'})` 的解析结果取决于 **default_scope**。训练真实链路安全：
  合并 config `default_scope='mmdet'`（继承 `_base_/default_runtime.py`），Runner.__init__ 先建 DefaultScope
  （mmengine `runner/runner.py` L389-393）再构建 dataloader；`build_from_cfg` 每次构建经
  `switch_scope_and_registry` 按当前 scope 分派（`registry/build_functions.py` L91-101）。
  实证（`init_default_scope('mmdet')` + 数据集同款 mmengine Compose 构建）：

```
[0] mmcv.transforms.loading.LoadImageFromFile
[1] mmdet.datasets.transforms.loading.LoadAnnotations
[2] mmcv.transforms.wrappers.RandomApply
[3] mmdet.datasets.transforms.transforms.Resize          ← 外层画布 Resize（mmdet 版）
[4] mmdet.datasets.transforms.transforms.RandomFlip      ← mmdet 版（翻掩码）
[5] mmdet.datasets.transforms.transforms.RandomFlip
[6] mmdet.datasets.transforms.formatting.PackDetInputs
RandomApply 内层: mmcv RandomChoiceResize；其嵌套 .resize = mmdet Resize（keep_ratio=True, bilinear）← 掩码感知
外层 Resize: keep_ratio=False, bilinear
[无 default scope 对照] 嵌套 .resize = mmcv Resize（不处理 gt_masks）—— 仅裸构建场景，正式训练不可达
```

- 端到端实证（`e2e_dataset.py`）：以对齐 config 直接 `DATASETS.build(train_dataloader.dataset)` 构建**真实
  CocoDataset**（2943 样本），`ds[i]` 全管线运行输出 `inputs=(3,800,800)`、`BitmapMasks(800,800)`；
  metainfo scale_factor 实测出现 0.7812(=800/1024)、0.8929(=800/896)、0.7353(=800/1088)——
  **抖动在真实数据上确实触发且经过中间档**。

**结论：子 config 覆盖在继承链下生效；正式训练路径（tools/train.py + Runner）下管线可达且按契约语义运行。**

## 6. 画布 800 与原 Resize(1333,800) 等价口径

- 数据方形性（契约 C4 前提）：扫三个标注 JSON 的 images 字段——train 2943 / validation 627 / test 2220 张，
  唯一 (w,h) 集合均为 {(1024,1024)}（全数据集 100% 方形）。
- 数学：方形 1024 图上 `Resize((1333,800), keep_ratio=True)` → factor=min(1333/1024, 800/1024)=0.78125 →
  恰 800×800；与 `Resize((800,800), keep_ratio=False)` 输出同形。
- 实证（§5c）：同一图分别过两个 Resize，**图像逐位相同（bitwise True）、掩码逐位相同、bbox 最大误差 0.0**。
  即对齐臂未触发抖动的样本路径与原版 resize 步骤完全等价；触发抖动的样本仅叠加契约要求的重采样退化。

## 7. 单变量纪律（全键深对比）与 caffe 载入约定

深对比方法：`Config.fromfile` 两份合并 config，递归扁平化全部键值逐键比较。**差异恰为 4 键**：

| 差异键 | 性质 |
|---|---|
| `train_dataloader.dataset.pipeline` | 预期（增强块替换） |
| `work_dir` | 预期（`…/augalign/msrcnn/…_augalign`） |
| `train_pipeline`（顶层同名变量） | 预期（管线绑定用变量本身被重定义，运行时只经上一行键生效） |
| `augalign_scales`（新增顶层变量） | 惰性 config 变量，无任何运行时消费者 |

其余全部一致，包括：model（MaskScoringRCNN/MaskScoringRoIHead/MaskIoUHead/num_classes=1、
**data_preprocessor mean=[103.530,116.280,123.675]/std=[1,1,1]/bgr_to_rgb=False**、backbone
`detectron2/resnet50_caffe` 预训练与 `style='caffe'`、train_cfg mask_thr_binary）、optim_wrapper(SGD)+
accumulative_counts=4、auto_scale_lr、param_scheduler、default_hooks（save_best='coco/segm_mAP' 等）、
train/val/test dataloader 全参、evaluator、数据路径与 metainfo、`filter_cfg=None`。

**caffe 载入约定检查（重点）**：原管线 `LoadImageFromFile` 仅多一个显式 `backend_args=None`，其余无特殊
flag（imdecode_backend='cv2'、color_type='color' 均为缺省）。实证构建两配置的首变换，实例属性完全一致
（`ignore_empty/to_float32/color_type/imdecode_backend/file_client_args/backend_args` 逐项相等）——
**对齐管线未丢失任何载入 flag**；BGR→RGB 约定在 model 侧 data_preprocessor，未被触碰。
`LoadAnnotations(with_bbox/with_mask)`、`PackDetInputs` 两臂 dict 完全相等（含 poly2mask=True 缺省一致，
全数据集标注为 COCO 多边形 → BitmapMasks 路径与原版相同）。

## 8. MS R-CNN 特检（掩码质量敏感的 mask-IoU 分支）

- 原始 ms-rcnn whu1024 config 不含自有管线（继承标准 coco_instance，同 Mask R-CNN）；MS R-CNN 专属件全部
  在模型侧（MaskScoringRoIHead、MaskIoUHead、`train_cfg.rcnn.mask_thr_binary=0.5`），深对比已证逐键未动。
- Mask-IoU 目标由打包后的 gt_masks（28×28 crop 的掩码目标）与预测掩码计算；grep
  `mask_scoring_roi_head.py`/`fcn_mask_head.py` 无 flip/scale_factor/homography 依赖（fcn_mask_head 中
  scale_factor 命中均为 deconv 上采样配置与 docstring，与数据元数据无关）。
- 对齐块对 GT 几何的操作仅为 nearest 重采样与精确翻转（4000/4000 次掩码-图像零错位、二值保持），
  不引入掩码破损/半透明边缘等副作用；`filter_cfg=None` 保持（本臂无裁剪，不产生空 GT 边界问题）。
- 行为副作用清单：flip 元数据与 scale_factor 元数据的记录性变化见下节，均无训练损失消费。

## 9. 发现的问题（分级）

**阻断：无。**

非阻断（建议/登记）：

1. **[登记] flip 元数据被第二个 RandomFlip 覆写**：`results['flip']/['flip_direction']` 只保留 vflip 的
   掷币结果（vflip 未触发时记为 False/None）。仅打包进 data_samples.metainfo；训练损失路径无消费者
   （mmdet/models 内仅 test TTA/测试 mixin 读取，本协议无 TTA 且 test 管线未变）。无行为影响。
2. **[登记] scale_factor 元数据非净因子**：抖动触发时记录末段因子（如 800/896=0.893）而非净 0.78125。
   同上，训练不消费；test 管线独立未动。无行为影响。
3. **[建议] 注册表 scope 依赖的裸构建隐患**：若绕过 Runner/默认 scope 直接构建本管线（单测、外部
   harness），`RandomChoiceResize` 内层 Resize 会解析为 mmcv 版（不缩放 gt_masks），掩码中间重采样
   语义**静默丢失**（最终形状仍正确，难以察觉）。正式训练路径已证不可达（default_runtime 的
   default_scope='mmdet' + Runner 初始化顺序）。建议：G2 smoke 的"增强实际触发"证据中纳入中间掩码
   尺度/scale_idx dump（本审核端到端已顺手提供了 scale_factor 0.8929/0.7353 这类指纹可直接复用）；
   家族级 harness 若裸构建管线须先 `init_default_scope('mmdet')`。
4. **[登记] 顶层新增 cfg 变量 `augalign_scales` 与 `train_pipeline` 重绑定**属预期 diff，惰性无运行时消费。

## 10. 审核中实际执行的主要命令（证据索引）

- `git log -1` / `git status --porcelain` / `git log --oneline -1 -- <两 config>`（commit 与文件状态）
- `Config.fromfile` 两 config + 递归扁平全键深对比；合并管线打印（`/tmp/g1_audit/augalign_msrcnn_audit.py` §0-3）
- `init_default_scope('mmdet')` 后 `mmengine.dataset.Compose` 构建 + 嵌套类解析打印（含无 scope 对照）
- 合成 1024² 数据：触发率/档位直方(4000)、中间态、NEAREST 往返 vs 单步掩码判别、bbox 净恒等、
  bilinear 往返退化、双翻转独立性与掩码同步(4000, χ²=1.22)
- `DATASETS.build(对齐 train dataset)` + `ds[i]` 真实数据端到端（inputs 3×800×800、掩码 800²、
  scale_factor 指纹 0.7812/0.8929/0.7353）
- 标注 JSON 全量 images 尺寸扫描（三划分唯一 (w,h)=(1024,1024)）
- 源码定位：mmcv processing.py RandomFlip/Resize/RandomChoiceResize、wrappers.py RandomApply、
  transforms/utils.py cache_randomness、mmdet transforms.py Resize/RandomFlip、structures/mask/structures.py
  BitmapMasks、mmdet/registry.py、mmengine registry/build_functions.py、runner/runner.py L389-393

## 11. 结论

对齐 config 对契约 C1-C6 的实现**精确**：C1 画布 800²（与原 Resize(1333,800) 在全方形数据集上逐位等价）、
C2/C3 独立 0.5/0.5 双向翻转（实证独立且掩码/框/图同步）、C4 五档原生空间 keep_ratio 抖动 + 无条件回缩
（图像 bilinear 往返退化、掩码 NEAREST 往返量化、坐标净恒等，均为实证确认）、C5 无任何额外增强、C6 顺序
正确；全键深对比差异恰为预期 4 键，caffe 载入与模型约定逐键保留；运行时可达性经真实数据端到端证实；
MS R-CNN 的 mask-IoU 分支无管线副作用。无阻断问题；4 项非阻断登记/建议如上（其中 scope 裸构建隐患建议
在 G2 smoke 证据设计中落实）。

VERDICT: PASS

---

## v2.0 复审记录

- 复审人：v2.0 契约变更复审子代理（独立于实现者，全部证据自行采集）
- 日期：2026-11-18；预注册依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` 文末「v2.0 契约修订」节（C4' = 抖动整项移除；C1/C2/C3/C5/C6 不变）
- 被审提交：`/home/wangcheng/project/mmdetection` @ **293306d9121f6ce46d5288834ac4e973bfa0915b**（v1.x ee43aab → v2.0 293306d 恰一个提交，5 config 文件 +10/−73）
- 环境：`/data2/wangcheng/envs/cvt2/bin/python`（py 3.9.18 / mmengine 0.10.7 / mmcv 2.1.0 / mmdet 3.3.0 仓本体，`sys.path` 置仓根）；复审脚本 `/tmp/audit_v2/{deepdiff_mmdet.py, build_check.py}`（不在被审仓内，未修改被审仓库任何文件）

### 1. 改动范围（git diff v1.x→v2.0）

本臂文件 `configs/whu1024/ms-rcnn_r50-caffe_fpn_1x_whu1024_augalign.py` 改动恰为：① 删顶层常量 `augalign_scales`；② 删管线 `RandomApply(prob=0.5, [RandomChoiceResize(scales=augalign_scales, keep_ratio=True)])` 整块；③ 头注释标题行 v1.2→v2.0 与抖动移除说明。原始 config 及其余文件零改动。工作树与 HEAD blob md5 逐字节一致（本臂 augalign+原始 config 两文件）；`git status` 仅无关 untracked `configs/nwpu/`（与 v1.x 相同）。

### 2. 验证证据

- **Config 全键深对比**：orig 336 叶 / aligned 342 叶；键级差异恰为 `train_pipeline`、`train_dataloader.dataset.pipeline`、`work_dir` 三键；`augalign_scales` 顶层变量已不存在；允许集外零差异（叶子级 only-orig/only-align 全位于被替换管线 list 内，含 `backend_args=None` 显式默认等价项，v1.x 已定）。caffe 载入约定、mask-IoU 头等本臂特有键全部在相等集内。
- **v2.0 管线语义（mmdet scope 实证构建）**：`mmcv.LoadImageFromFile → mmdet.LoadAnnotations → mmdet.Resize((800,800), keep_ratio=False, bilinear) → mmdet.RandomFlip(0.5,h) → mmdet.RandomFlip(0.5,v) → mmdet.PackDetInputs`。断言通过：无 RandomApply/RandomChoiceResize 残留；Resize 唯一 keep_ratio=False；双 RandomFlip 两独立实例（`is not`）参数 (0.5,h)/(0.5,v)；顺序合规。v1.x 已证的独立掷币机制（mmcv2 每实例独立 `np.random.choice`，无共享状态）零改动未破坏。
- **真实数据抽验说明**：本轮六臂抽验按任务规格选 maskrcnn 与 rs4d 两臂跑真实数据端到端（同族同管线结构，maskrcnn 实证 scale_factor 恒单值 (0.78125,0.78125)+画布恒 800²+翻转独立 χ²=0.998）。本臂判定依据自证链条：git diff 恰为删抖动块 + 全键深对比零被动 + 本臂管线实证构建语义正确（画布 800² 与 v1.x 同口径）。

### 3. 结论

v2.0 改动恰为 C4 抖动块整项移除（含惰性常量）；非管线键零被动；管线=Resize(800², keep_ratio=False)+双独立 RandomFlip+PackDetInputs，符合 C4'/C1/C2/C3/C5/C6 与 C6 顺序。非阻断登记：头注释「契约: …C4 重采样抖动…」行未随标题行同步更新（陈旧注释，纯文档瑕疵，无语义影响）。

VERDICT(v2.0): PASS
