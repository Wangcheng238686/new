# AUGALIGN 对比算法增强对齐战役·阶段性汇总（2026-11-21 17:00）

> 家族: AUGALIGN-WHU/NWPU(v2.0/v2.1) + 新增基线(v2.2) | 预注册全程:
> docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md (v1.0→v2.2)
> 契约: 纯双翻转(hflip+vflip 各0.5,其余全关); NWPU 附 resize 原样原则

## 一、门禁完成度

| 门 | 状态 |
|---|---|
| G1 独立审核 | **28/28 PASS**（WHU 12 + NWPU 12 + yolo26 2 + InternImage 2；含 rsiisn B1 修复复审、InternImage B1(optimizer hook) R1 改判、v2.0 契约变更逐臂复审，全轨迹留档 docs/reviews/） |
| G2 smoke | **26/26 过**（WHU 12 + NWPU 11 + yolo26 2 + InternImage 2；maskrcnn-WHU 首跑 NaN 同迭代不复现=孤立随机事件） |
| EXP-ID | 0054..0081 全部发号登记 |

## 二、对齐结果（截至 17:00，test 口径，bbox/segm）

### WHU-1024（Ours 锚点 .764/.734 不变）
| 臂 | 原版(各自增强) | 对齐版(纯双翻转) | Δ |
|---|---|---|---|
| maskrcnn | .709/.682 | .698/.671 | −1.1/−1.1 |
| msrcnn | .688/.677 | .680/.669 | −0.8/−0.8 |
| htc | .727/.692 | .717/.680 | −1.0/−1.2 |
| rsiisn | .742/.721 | .742/.720 | 0/−0.1 |
| InternImage-T* | (新增) | .706/.673 | — |
| yolo11 / yolo26 | .767/.668 / (新增) | test 进行中 | |

### NWPU VHR-10（Ours 锚点 .734/.683 不变；val 兼任 test）
| 臂 | 原版 | 对齐版 | Δ |
|---|---|---|---|
| maskrcnn | .501/.491 | .479/.489 | −2.2/−0.2 |
| msrcnn | .515/.527 | .509/.520 | −0.6/−0.7 |
| htc | .589/.513 | .584/.519 | −0.5/+0.6 |
| rsiisn | .581/.629 | **.609/.647** | **+2.8/+1.8(反超)** |
| yolo11 | .710/.639 | .704/.624 | −0.6/−1.5 |
| yolo26* | (新增) | .712/.637 | — |
| rtmdet | .596/.463 | **.440/.369** | **−15.6/−9.4** |
| InternImage-T* | (新增) | .280/.284 | —(12ep 未充分收敛,见§四) |

## 三、核心科学发现（论文叙事主轴）

**对齐效应单调映射原版增强强度**：轻增强系(rsiisn 单尺度+hflip)Δ≈0；
经典两阶段 −1pt 量级；YOLO 系 −1.5；**重增强依赖型 rtmdet −15.6**——
"mosaic/mixup 撑起的分数不是架构优势"的最有力证据。rsiisn 反超(+2.8)
进一步说明部分原版增强在小数据遥感场景为负收益。Ours(轻增强出身)在
对齐协议下的领先含金量提升。

## 四、登记事项与已知偏差

1. NWPU InternImage-T: COCO-1x 原配方 12ep 在 520 图上未充分收敛
   (末段仍上行)——是否延长 24ep 待用户拍板(延长=非原版调度,须登记)。
2. WHU condinct: 三次死于 d2 流式采样/worker 异常(IndexError@5879 →
   worker Aborted ×2),ASPECT_RATIO_GROUPING=False 偏差已登记;等独占卡再战。
3. NWPU condinct: 死于 19499/19500 无周期存档全损,待重训(~3.5h)。
4. condinct/WHU 的 r3 已跑 12839/90000 iter 亦损(同 2)。
5. yolo26 输出目录嵌于 yolo11seg/ 层级下(name 层隔离,无冲突;复审建议项)。
6. 事故史: 3 次系统级集群死亡(02:41 OOM 我方调度过载/04:29-05:05 原因
   未定/会话重启×2)——断点+resume 体系经受住考验,资产零永久损失(除 §四.3)。

## 五、执行态(17:18)

在跑: GPU0=WHU rtmdet(22G,300ep) | GPU1=NWPU rs4d(19G,ep~450/800) |
GPU2=NWPU m2f(28G) | GPU3=WHU solov2(17G,~41k/90k iter)
排队: WHU yolo11/yolo26 test、NWPU condinct 重训、WHU catnet/m2f/maskdino、
NWPU maskdino/solov2、(诅咒臂)WHU condinct
git: 本仓领先远端 ~40 提交(含 28 份审核/预注册 v1.0-v2.2/全部实现)
