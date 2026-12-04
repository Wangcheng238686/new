# G1 独立审核报告：AUGALIGN-NWPU v2.1 / YOLO11s-seg 臂（--dataset 开关扩展）

> 审核人：G1 独立子代理（独立于实现者与 WHU 侧两任审核人，全部证据自行重跑，未采信实现者自验）
> 日期：2026-11-19　仓库：/home/wangcheng/project/new（被审提交 `b3a1e1cf`；`git diff b3a1e1cf -- <script>` 为空、`git diff b3a1e1cf HEAD -- <script>` 为空，工作区与 HEAD 均无再改动）
> 契约依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.0 修订（纯双翻转，C4' 多尺度抖动整项移除）+ NWPU 扩展附则 v2.1（yolo 行=LetterBox(640)，原 run imgsz=640 同款；YOLO 脚本加 `--dataset nwpu` 开关）
> 环境：ultralytics 8.4.133 @ `/data2/wangcheng/envs/cvt2`（与原 NWPU run 同环境，原日志头部实证）

## 0. 审核范围

- 被审脚本：`portable_sam2_explicit_coarse/scripts/baselines/run_yolo11s_seg_whu1024_augalign.py`（未修改任何被审文件，临时脚本均在 /tmp）
- 参照：原 NWPU run 日志 `logs/baselines/yolo11s_seg_nwpu_default_train_20260903_103905_pid2668926.log`（overrides 行 + 520/130 扫描计数 + nc=10）；WHU 侧已过审报告 `docs/reviews/augalign_whu_yolo11_20261118.md`（v1.x G1 + v2.0 复审，方法论参照）
- 审核工具：`/tmp/augalign_nwpu_yolo_v21_test.py`（合成分布）、`/tmp/augalign_nwpu_yolo_v21_e2e.py`（真实 NWPU data.yaml 构池）、`/tmp/augalign_nwpu_yolo_v21_overrides.py`（115 键逐键对照），均用 `/data2/wangcheng/envs/cvt2/bin/python` 执行
- 种子与实现者 verify-aug（200000+i）、v1.x G1（9173000/5511000+i）、v2.0 复审（6248000/13572460+i）均不相交（本审核 80219000+i / 27182800+i / 31415900+… / 57721600+… / 16180300+…）

## 1. diff 审计（b3a1e1cf 恰为 --dataset 开关本体）

`git diff b3a1e1cf^ b3a1e1cf -- <script>`（+25/−8）全部改动：

1. 模块常量 `DATA_YAML`/`PROJECT`/`NAME` → `DATA` 字典（'whu'/'nwpu' 两键）。**whu 三值与旧常量逐字符相同**（data_yaml/project/name 三串 diff 前后零字节差），NWPU 三值为新增；
2. `run_train(smoke, device)` → `run_train(smoke, device, dataset='whu')`：函数体内仅三处取值替换（`DATA_YAML`→`cfg_d['data_yaml']`、`PROJECT`→`cfg_d['project']`、`NAME`→`cfg_d['name']`），**default='whu'**；
3. main 接线：新增 `--dataset`（choices=['whu','nwpu']，**default='whu'**），透传 run_train。

**训练口径与增强零变化的形式化核验**：diff 全部 +/- 行中 grep 训练键（epochs/batch/imgsz/seed/patience/优化器/17 增强超参/plots/workers/val/exist_ok/trainer），仅 `run_train` 签名行因含 "dataset" 一词出现——`model.train(...)` 调用体逐字节未动。增强管线代码（`AugAlignFlips`/`AugAlignYOLODataset.build_transforms`/`build_trainer_class`/`run_verify_aug`）在 diff 中零出现，v2.0 过审实现原样沿用。**WHU 默认路径回归**：`--dataset` 缺省='whu' + DATA['whu'] 三值逐字回归 + verify-aug 分支不取 dataset → 无参调用与 b3a1e1cf^ 行为逐位等价。旧常量名（DATA_YAML/PROJECT/NAME 裸名）残留零命中；外部引用仅 `augalign_smoke_whu.sh` L96 与 `augalign_full_whu.sh` L62（只传 --mode/--device，缺省 whu，接口无耦合）。

同 commit 另一文件为预注册文档 +37 行（NWPU 附则本体），非代码。

## 2. NWPU 数据可达性与路径空格处理 — 成立

- `data.yaml`（路径含空格 `/data1/wangcheng/dataset/NWPU VHR-10 dataset/yolo_seg/data.yaml`）由官方 `check_det_dataset` 解析：nc=10、10 类名、path/train/val 拼接正确（e2e D1 PASS）。ultralytics 全链路为 Python 字符串/os.path 操作，空格无 shell 引用层，yaml 内 path 字段带空格逐字生效；
- images/train 520 / images/val 130、labels 对应 520/130，与原 run 日志扫描行（"520 images, 0 backgrounds, 0 corrupt" / "130 images, 0 backgrounds, 0 corrupt"）及 v2.1 附则（520/130）一致；images/ 下无 test split——附则「130 val 兼任 test 终评」成立；
- 含空格路径的 im_files 520/520 全量 os.path.isfile（e2e D8 PASS）；原 NWPU run 用同一路径完成 100ep 训练，为最强历史证据；
- 权重同一性：`WEIGHTS='/home/wangcheng/project/new/yolo11s-seg.pt'` 与原 run 的 `scripts/baselines/yolo11s-seg.pt` md5 相同（`0a0febcb560f334cb78ae8922382bf74`），起点无第二变量；
- **关键事实登记：520/520 全部非方形**（原生形状集合 500+ 种，(358,709)…(1028,1728)）——v2.1 附则「NWPU 图非原生方形」在数据侧证实，WHU 侧方图假设（LetterBox 恒等 pad=0）在此不适用，专项验证见 §4-E/§5。

## 3. 口径对照（原 NWPU run overrides 行 115 键逐键 diff）

`/tmp/augalign_nwpu_yolo_v21_overrides.py`：解析原 run overrides 行 115 键，与「get_cfg() 默认 + 脚本 run_train(dataset='nwpu') 全部 kwargs」合成口径逐键对照（剥 ANSI 色码、布尔打印差异归一；model/task 为 YOLO(WEIGHTS)/trainer 类注入键单列）：

| 类别 | 键 | 原 run | 对齐版 | 判定 |
|---|---|---|---|---|
| 训练口径 | epochs/batch/imgsz/seed/patience | 100/16/640/0/100 | 同（train 模式） | ✓ |
| 数据 | data（含空格 NWPU yaml）/fraction=1.0/single_cls=False/cache=False/rect=False | — | 同（未传=默认同值） | ✓ |
| 优化器 | optimizer=auto/lr0/lrf/momentum/weight_decay/warmup_*/cos_lr/nbs/amp/deterministic | — | 全部默认未传 | ✓ 等价 |
| 选模 | val=True/overlap_mask=True/mask_ratio=4/close_mosaic=10（fitness best.pt 由 trainer 继承，v1.x G1 §2 已证） | — | 同 | ✓ |
| 起点 | yolo11s-seg.pt（md5 同一）+ nc=10（data.yaml 推出）+ task=segment（SegmentationTrainer） | — | 同 | ✓ |
| 运行 | workers=8/exist_ok=True/device | 8/True/0 | 8/True/传入 | ✓ |
| **增强（唯一变量）** | mosaic/fliplr/hsv_h/hsv_s/hsv_v/translate/scale/erasing | 1.0/0.5/0.015/0.7/0.4/0.1/0.5/0.4 | 全 0；hflip/vflip 由 AugAlignFlips(0.5,0.5) 承接 | ✓ 预期内（8 键） |
| 增强（原已 0） | mixup/cutmix/copy_paste/bgr/degrees/shear/perspective/flipud/multi_scale | 已 0/False | 显式 0/False | ✓ 无差（erasing 为分类惰性键，segment 任务两侧均未生效，v1.x G1 已证代码路径） |
| 日志 | plots | True | **False** | 非阻断（§6-1） |
| 输出 | project/name | …/yolo11seg/yolo11s_seg_nwpu_default | …/augalign/yolo11seg/yolo11s_seg_nwpu_augalign | ✓ 契约要求新增目录 |

**预期外差异：零。** 与 WHU 侧 §3 表逐行同构（两原 run 增强默认同套 ultralytics 配方），差异集恰为「增强 + 输出目录 + plots」。

## 4. 独立合成复测（/tmp/augalign_nwpu_yolo_v21_test.py，N=3000，双种子）

```
A1 四态 0.257/0.247/0.258/0.238（5σ 内≈0.25 each）            PASS
A2 h/v 独立性 phi=-0.0102                                      PASS
A3 画布恒 640（0 违规）                                        PASS
A4 bbox 四态解析映射+宽高恒 400/400（0 违规）                  PASS
A5 输出=纯翻转置换 bit-exact 3000/3000（无插值残留核心断言）    PASS
A6 segments 角点映射 3000/3000                                 PASS
B1 第二组种子 0.242/0.253/0.258/0.247                          PASS
C  强制 h/v 翻转==官方 RandomFlip(img/bbox/seg) 1000 次双方向  PASS
D  LetterBox(640) 640²输入像素+坐标恒等 300 次随机图            PASS
E1 非方图 LetterBox pad=114 居中+内容 bit-exact（3 尺寸）      PASS
E2 非方图 bbox 画布坐标平移正确                                PASS
E3 非方图 [LB+翻转]==官方 [LB+RandomFlip]（h/v×3 尺寸）        PASS
E4 非方图随机四态≈0.25+宽高恒等（3 尺寸×1000）                 PASS
合计 13/13 PASS
```

E 组为 v2.1 新增专项（WHU 侧无此风险面）：模拟 NWPU 加载后长边 640 短边不足的非方形工作图 (640,512)/(512,640)/(640,384)，验证 LetterBox 居中 pad 语义、bbox 按 640² 画布坐标（而非内容区坐标）的翻转映射、与官方 [LetterBox+RandomFlip] 串联逐位等价、四态分布与宽高等距不变。**非方形翻转在 pad 画布上语义正确，坐标恒等性（宽高不变、无畸变）保持。**

## 5. 端到端构池（/tmp/augalign_nwpu_yolo_v21_e2e.py，真实 NWPU data.yaml）

```
D1  check_det_dataset 解析含空格 yaml：nc=10、path/train/val  PASS
D2  train 管线 == [LetterBox, AugAlignFlips, Format]          PASS
D2b LetterBox 参数 (640², auto=False, scaleup=True, center)   PASS
D3  val 管线 == 官方 [LetterBox(scaleup=False), Format]       PASS
D4  train=520 val=130（与原 run 扫描行一致）                   PASS
D4b 原生尺寸：520/520 非方形（登记）                           PASS
D5  输出 3×640×640（10/10）                                    PASS
D5b load_image 长边=640（imgsz=640 工作画布同款）              PASS
D5c 归一化 bbox∈[0,1]（10/10）                                PASS
D5d seg 掩码样本存在                                           PASS
D6  同 index 连续抽取不同率 29/35=0.83（期望 0.75，增强触发）  PASS
D7  close_mosaic 重建后管线组成不变                            PASS
D8  含空格 im_files 520/520 存在                              PASS
合计 13/13 PASS
```

注入完备性沿用 v1.x G1 §2 / v2.0 复审 V2 的 8.4.133 框架锚点（v8_transforms 唯一组装点被 augment 分支覆写绕开；BaseDataset.__getitem__ 唯一数据侧入口；trainer 类注入受支持；close_mosaic 无副作用）——该部分代码在 b3a1e1cf 中零字节改动，e2e D2/D3/D7 为重证采样。

## 6. verify-aug 模式实跑

```
$ python run_yolo11s_seg_whu1024_augalign.py --mode verify-aug
YOLO v2.0 认证: none~0.250 h~0.241 v~0.256 hv~0.253 (期望各0.25) 违规 0/3000
```

verify-aug 不取 dataset（合成数据，固定种子 200000+i），输出与 WHU v2.0 复审 V4 记录逐位一致，且与本审核 §4 独立双种子分布交叉吻合。入口默认 verify-aug 不训练，`--mode` choices 不变。

## 7. smoke/train 静态检查

- `--mode train --dataset nwpu`：口径见 §3（100ep 完整协议）；输出 `nwpu_vhr10_baselines/augalign/yolo11seg/yolo11s_seg_nwpu_augalign`；
- `--mode smoke --dataset nwpu`：epochs=2、val=False、name 追加 `_smoke`，与全量目录分离不覆写；增强对齐路径与 train 同一 run_train（仅 epochs/val/name 三处分支）；
- `--dataset` 缺省 whu：WHU 行为逐位回归（§1）。

## 8. 问题分级

**阻断：无。**

**非阻断（登记，不阻碍 G2）：**
1. `plots=False` 与原 NWPU run（True）不同——沿用 WHU 侧登记，仅影响图表产物；G3 发射如需对齐原 run 产物可改回。
2. `build_dataset` 中 `fraction=1.0` 硬编码、rect 未合并 cfg——沿用 WHU 侧登记，当前参数下逐键等价。
3. docstring L7-10 保留 v1.x 抖动历史括注（v2.0 复审已登记）；且脚本名/docstring 仍称 "whu1024" 而实为 whu/nwpu 双数据集——命名遗留，无行为影响，建议 G3 时清理。
4. 输出目录结构：对齐版 project 比 NWPU 原 run 少一层 name 嵌套（原 run save_dir 双层）；WHU 侧同构已过审，不影响训练口径，登记供归档对照。
5. NWPU 全量非方形下 LetterBox 每图 pad（WHU 方图恒等 pad=0）——v2.1 附则 yolo 行=LetterBox(640) 已逐字批准此约定，实测语义正确（§4-E/§5）；论文口径表述为「双向翻转 + LetterBox(640)」时应知悉 pad 的存在。
6. 残留不对称条款（Ours 实跑含插值退化抖动、对齐臂无）按 v2.1 附则同样适用于 NWPU，属诚实披露的契约内不对称。

## 9. 结论

diff 恰为 `--dataset` 开关本体（WHU 三值逐字回归、训练/增强口径零字节漂移）；NWPU 数据含空格路径全链路可达且与原 run 同源同量（520/130、nc=10、权重 md5 同一）；115 键 overrides 逐键对照差异集恰为「8 增强键 + 输出目录 + plots」；独立双种子合成复测 13/13（含非方形 pad 专项）、真实数据端到端构池 13/13、verify-aug 实跑 0 违规。v2.0 纯双翻转契约在 NWPU 扩展上实现正确，同意进入 v2.1 G2 smoke 门（NWPU 臂）。

VERDICT: PASS
