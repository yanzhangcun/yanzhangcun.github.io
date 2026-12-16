---
layout: post
title: "从标注到复核——用 YOLOv8 与 X-AnyLabeling 检测安全帽"
slug: yolov8-object-detection
date: 2026-12-16
topic: "Computer Vision"
author: Zhangcun Yan
tags: [目标检测, YOLOv8, X-AnyLabeling, ONNX]
excerpt: "从一张公交车照片的五列标签入手，追踪 YOLOv8n 的三尺度特征和边框解码，再以安全帽检测为例，检查数据划分、ECA 对照实验和 ONNX 预标注中的常见错误。"
---

<article class="vision-note" lang="zh-CN" markdown="1">

一张图里有两个人，一个戴着安全帽，另一个没戴。给后者标 `person`，矩形应该框住整个人，还是只框头部？这取决于数据集对类别的定义。**一行格式完全正确的标签，也可能让模型学错目标。**

在交叉口视频里，这个区别同样重要。若一批图框的是骑行者，另一批图框的是人和车的整体，即使检测器每帧都找到了同一个人，框底边的中点也会跳动。用它近似路面接触点时，标注口径的差异就会传到轨迹里。下面从一个矩形开始，逐步检查标签、网络和预标注结果。

<nav class="vision-index" aria-label="本篇目录">
  <a href="#yolo-labels">01　标注与坐标</a>
  <a href="#yolo-training">02　基线实验</a>
  <a href="#yolo-features">03　三尺度特征</a>
  <a href="#yolo-head">04　边框解码</a>
  <a href="#yolo-eca">05　ECA 对照</a>
  <a href="#yolo-onnx">06　预标注复核</a>
</nav>

<h4 id="yolo-labels">01　把一个矩形写成五个数</h4>

[SHWD 安全帽数据集](https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset)把佩戴安全帽的目标记为 `hat`，把未戴安全帽的头部记为 `person`。本文转换时约定 `0 = hat`、`1 = person`。对开头那张图，第二个框应贴合头部。若沿用街景数据集里行人全身框的定义，类别名相同，训练目标却变了。

先用一张有明确像素坐标的街景照片检验转换程序。**图 1 用的是另一份类别表**，其中编号 0 指行人，编号 1 指公交车。这组标签只用来演示换算。

<figure>
  <a href="assets/images/yolov8/box-coordinates.jpg" target="_blank" rel="noopener" aria-label="查看图 1 原图（新窗口）"><img src="assets/images/yolov8/box-coordinates.jpg" width="1200" height="651" loading="lazy" decoding="async" alt="公交车和四个行人的矩形框，黄点标示用于换算的行人框中心"></a>
  <figcaption>图 1　像素坐标与 YOLO 标签。原图宽 810、高 1080 像素，右侧每一行对应左侧的一个目标。</figcaption>
</figure>

按 [YOLO 检测格式](https://docs.ultralytics.com/datasets/detect/)，每个目标占一行，依次写类别编号、中心横坐标、中心纵坐标、宽和高。原图宽为 `W`、高为 `H`，左上角为原点。横向量除以 `W`，纵向量除以 `H`。图中黄色圆点所在的行人框从 `(48, 398)` 延伸到 `(245, 902)`，中心位于 `(146.5, 650)`，宽 197 像素，高 504 像素。

```python
def yolo_row(cls, box, W, H):
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
        raise ValueError("检查框的方向、范围和图像尺寸")
    cx, cy = (x1 + x2) / (2 * W), (y1 + y2) / (2 * H)
    w, h = (x2 - x1) / W, (y2 - y1) / H
    return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"

print(yolo_row(0, (48, 398, 245, 902), 810, 1080))
# 0 0.180864 0.601852 0.243210 0.466667
```

再把标签读回来，用 `x₁ = (cx − w/2) × W` 和 `x₂ = (cx + w/2) × W` 还原横坐标，纵坐标同理。把框画回原图，四舍五入到像素后应与原框重合。只检查四个数是否在 0 和 1 之间，查不出把宽高用反、把左上角当作中心等错误。

<h4 id="yolo-training">02　用 X-AnyLabeling 建立可比较的基线</h4>

回到安全帽案例。在 [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling/blob/main/docs/zh_cn/user_guide.md) 中导入图片和类别表，先选取近处、远处、遮挡、逆光和无目标的样例，由两人独立画框。把有争议的例子并排看，约定遮挡时框到哪里、模糊到什么程度需要复审，再开始批量标注。

1. **保留原始标注。** 用水平矩形框标记对象，保留可编辑的 JSON。全图扫一遍，特别检查画面边缘和被前景遮挡的小目标。把确实没有目标的图片与尚未检查的图片分开。
2. **按采集单元划分。** 视频先按机位、拍摄时段或完整片段分组，再抽帧。若目标是评估新机位的表现，就把整个机位留给测试集。相邻帧分入训练和测试两侧会高估泛化能力。
3. **导出并抽检。** 按 `classes.txt` 中先 `hat` 后 `person` 的顺序导出 YOLO 水平框（HBB）。检查 `images/train/a.jpg` 与 `labels/train/a.txt` 同名，验证集和测试集分别使用 `val`、`test` 子目录。SHWD 原始的 VOC XML 需先转换，并核对坐标原点和边界约定。

将下面的 `data.yaml` 放在实验目录中，`path` 改为数据集根目录的绝对路径。先用原始 YOLOv8n 跑一次[基线训练](https://docs.ultralytics.com/modes/train/)。下列轮数、批大小和随机种子仅是示例设置。

```yaml
path: D:/datasets/helmet
train: images/train
val: images/val
test: images/test
names:
  0: hat
  1: person
```

```python
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")
    model.train(data="data.yaml", imgsz=640, epochs=50,
                batch=8, seed=7, project="runs", name="helmet-base")
```

看验证结果时，把两类的精确率和召回率分开。若关心未戴帽者，先找出漏检的 `person` 头部，再看这些框是否集中在远处。可以把**缩放到网络输入后**的框高作为分组依据。以原图 1920 × 1080 等比缩放并补边到 640 × 640 为例，原来高 24 像素的头部只剩 8 像素。这个数值直接关系到下一步该看哪层特征。

<h4 id="yolo-features">03　沿着一个小目标读 YOLOv8n</h4>

[网络配置 yolov8.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v8/yolov8.yaml) 中的每一行用 `[from, repeats, module, args]` 描述输入来源、重复次数、模块和参数。读图 2 时，可以从右侧的 P3 反向追踪到主干第 4 层。这样能看到高分辨率的位置信息如何与深层语义汇合。

<figure>
  <a href="assets/images/yolov8/yolov8n-architecture.png" target="_blank" rel="noopener" aria-label="查看图 2 原图（新窗口）"><img src="assets/images/yolov8/yolov8n-architecture.png" width="1400" height="981" loading="lazy" decoding="async" alt="YOLOv8n 从主干网络到多尺度融合和检测头的连接图"></a>
  <figcaption>图 2　YOLOv8n 在 640 × 640 输入下的特征流。蓝色箭头表示跨层连接，尺寸按通道数、高、宽排列。</figcaption>
</figure>

**主干网络。** 步长为 2 的卷积逐级降低空间分辨率。第 4、6、9 层分别提供步长为 8、16、32 的特征。末端的 SPPF 对降维后的特征连续做三次步长为 1、核大小为 5 的最大池化，拼接池化前后的四组结果，在不改变特征图宽高的条件下汇集不同范围的上下文。

**跨层融合。** 第 13 层把特征上采样至 80 × 80。第 14 层的 `[[-1, 4], 1, Concat, [1]]` 把上一层的 128 个通道与第 4 层的 64 个通道拼成 192 个通道。随后第 15 层输出 P3。沿着反方向再下采样两次，得到第 18 层的 P4 和第 21 层的 P5。

<figure>
  <a href="assets/images/yolov8/c2f-bottleneck.png" target="_blank" rel="noopener" aria-label="查看图 3 原图（新窗口）"><img src="assets/images/yolov8/c2f-bottleneck.png" width="1400" height="480" loading="lazy" decoding="async" alt="C2f 的通道拆分、串联的 Bottleneck 及其输出拼接"></a>
  <figcaption>图 3　C2f 保留两条初始分支以及每次变换的输出。右侧画出了启用残差连接的 Bottleneck。</figcaption>
</figure>

在 [C2f 的前向计算](https://github.com/ultralytics/ultralytics/blob/v8.3.0/ultralytics/nn/modules/block.py)中，首个卷积把特征映射到 `2c` 个通道，分成两支。一支保留，另一支依次通过 `n` 个 Bottleneck。把起初的两支和每个中间结果一起拼接，就有 `(2 + n)c` 个通道。以图 2 第 4 层为例，`c = 32`、`n = 2`，末端卷积把 128 个通道融合为 64 个。

三张特征图的每个空间位置各产生一组候选预测。对边长为 `S` 且能被 32 整除的方形输入，总数是 `N = (S/8)² + (S/16)² + (S/32)²`。

<div id="yolo-grids">
  <table>
    <caption>输入边长 <span>640</span> 像素时的候选位置</caption>
    <thead><tr><th scope="col">特征层</th><th scope="col">步长</th><th scope="col">特征图</th><th scope="col">位置数</th></tr></thead>
    <tbody>
      <tr><th scope="row">P3</th><td>8</td><td>80 × 80</td><td>6400</td></tr>
      <tr><th scope="row">P4</th><td>16</td><td>40 × 40</td><td>1600</td></tr>
      <tr><th scope="row">P5</th><td>32</td><td>20 × 20</td><td>400</td></tr>
    </tbody>
    <tfoot><tr><th colspan="3" scope="row">候选位置合计</th><td>8400</td></tr></tfoot>
  </table>
</div>

在 640 像素的输入上，前面那个 8 像素高的头部只相当于 P3 的一个步长。步长描述相邻采样点的间隔，不能据此断言模型能否检出它。把输入边长换成 960 像素，头部变成 12 像素高，候选位置从 8400 增至 18900，达到原来的 2.25 倍。增加分辨率是否值得，可以用远处目标的召回率和单帧耗时来判断。

<h4 id="yolo-head">04　从 66 个数解码出一个框和两个类别分数</h4>

以下按 Ultralytics v8.3.0 的常规 [Detect 检测头](https://github.com/ultralytics/ultralytics/blob/v8.3.0/ultralytics/nn/modules/head.py)说明。两类任务中，每个位置的回归分支给出 `4 × 16 = 64` 个数，分类分支给出两个数。核对张量时，先问清楚看到的是解码前的分支输出，还是解码后的预测。

<figure>
  <a href="assets/images/yolov8/detection-head.png" target="_blank" rel="noopener" aria-label="查看图 4 原图（新窗口）"><img src="assets/images/yolov8/detection-head.png" width="1400" height="474" loading="lazy" decoding="async" alt="回归分支把四组离散分布解码成边框，分类分支给出各类别分数"></a>
  <figcaption>图 4　同一位置的两个预测分支。回归分支先计算四条边的距离，分类分支给出类别分数。</figcaption>
</figure>

**回归分支。** 以左边界为例，把从特征点到左边界的距离分为 0 至 15 共 16 档。对这一组输出做 softmax，得到各档概率，再求加权平均。假设概率只落在第 2、3 档，分别为 0.25 和 0.75，期望距离就是 `2 × 0.25 + 3 × 0.75 = 2.75`。在步长为 8 的 P3 上，对应输入图中的 22 像素。其余三条边同理。

**分类分支。** 对两个类别的输出分别做 sigmoid，得到 `hat` 和 `person` 的分数。这个检测头没有另设目标存在性分数。解码后，一个位置有四个框参数和两个类别分数。批大小为 1、输入为 640 × 640、未内置非极大值抑制（NMS）时，三层拼合后的形状为 **`[1, 6, 8400]`**。其中的 8400 统计候选位置，最终框数还取决于阈值和去重过程。

**训练时谁负责这个目标？** [任务对齐分配器](https://github.com/ultralytics/ultralytics/blob/v8.3.0/ultralytics/utils/tal.py)在真实框内考虑候选点，综合目标类别分数和预测框的定位质量进行匹配。[检测损失](https://github.com/ultralytics/ultralytics/blob/v8.3.0/ultralytics/utils/loss.py)对所有位置计算分类误差，对正样本另计框重叠误差和分布焦点损失（DFL）。若真实头部漏标，该处预测得不到对应的正样本监督。排查漏检时，先翻看该类样本的原始标注。

<h4 id="yolo-eca">05　把加入 ECA 设计成一次对照实验</h4>

如果远处目标仍频繁漏检，可以提出两个不同的假设。一个是缩放后细节不足，另一个是现有特征的通道权重不合适。前者用改变分辨率来检验，后者可以尝试 [ECA 通道注意力](https://arxiv.org/abs/1910.03151)。同时改动两项，即使结果改善，也很难解释改善来自哪里。

下面是一个固定卷积核宽度为 3 的简化实现。先把每个通道的空间响应取平均，再沿通道轴做一维卷积，最后把权重广播回原特征图。

```python
import torch
from torch import nn

class ECA(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Conv1d(1, 1, 3, padding=1, bias=False)

    def forward(self, x):
        s = x.mean(dim=(2, 3))            # B × C
        a = self.mix(s[:, None, :])       # B × 1 × C
        w = a.squeeze(1).sigmoid()        # B × C
        return x * w[:, :, None, None]

x = torch.randn(1, 256, 20, 20)
assert ECA()(x).shape == x.shape
```

这段自检只验证模块保持形状。接入网络时，先按 [自定义模块说明](https://docs.ultralytics.com/guides/model-yaml-config/)让解析器能找到 `ECA`，构造函数不接收参数，因此在第 9 层 SPPF 之后插入 `[-1, 1, ECA, []]`。建议逐条核对跨层连接。

- 第 4、6 层在插入位置之前，引用保持原值。原第 12 层变成第 13 层，引用它的拼接层应改用 `[-1, 13]`。
- 若希望 P5 的旁路也经过 ECA，就让新的第 21 层引用 `[-1, 10]`。保留 `[-1, 9]` 仍可能正常运行，却绕过了这条路径上的注意力模块。
- 检测头的输入由 `[15, 18, 21]` 改为 `[16, 19, 22]`。层号变化还会影响预训练参数的名称匹配，需记录实际载入了哪些层。

先比较原模型在 640 与 960 输入下的表现，再固定为 640 比较有无 ECA。每组使用相同的数据划分、训练预算、增强策略和一组相同的随机种子。按**原图框高**或**统一折算到 640 后的框高**划分小目标，确保同一个样本在各组里属于同一档。分别报告分组召回率、各类 AP、mAP50–95 及同一硬件上的推理耗时。测试集留到方案确定后再使用。

<h4 id="yolo-onnx">06　把模型送回标注工具，先复核一张图</h4>

从基线训练输出中找到验证表现最佳的权重，将路径换成实际文件位置，按 [Ultralytics 导出说明](https://docs.ultralytics.com/modes/export/)生成固定输入尺寸的 ONNX 模型。这里沿用普通 YOLOv8 检测模型，并把 NMS 留给标注工具。

```python
from ultralytics import YOLO

model = YOLO("runs/helmet-base/weights/best.pt")
assert model.names == {0: "hat", 1: "person"}
onnx_path = model.export(format="onnx", imgsz=640, batch=1,
                         dynamic=False, nms=False)
print(onnx_path)
```

用 [Netron](https://netron.app/) 查看输入、输出和类别元数据。图 5 留了一道核对题。输入同样是 `[1, 3, 640, 640]`，能否直接把这个文件交给上面的两类检测器？

<figure>
  <a href="assets/images/yolov8/netron-output.jpg" target="_blank" rel="noopener" aria-label="查看图 5 原图（新窗口）"><img src="assets/images/yolov8/netron-output.jpg" width="1200" height="598" loading="lazy" decoding="async" alt="Netron 右侧属性栏显示输入为一张 640 像素方图，输出为一乘 25200 乘 85"></a>
  <figcaption>图 5　在 Netron 右下角核对输出维度。这张截图来自另一个模型，作为对照。</figcaption>
</figure>

不能。截图中的输出为 `[1, 25200, 85]`，类别表还包含公交车、自行车等通用类别。即使交换后两维，候选数和通道数仍与 `[1, 6, 8400]` 不符。此时应先核对权重文件、模型类型和导出选项。修改类别名称或强行重排数组都无法补救选错模型的问题。

把下面的配置与实际导出的 `best.onnx` 放在同一目录。按 [X-AnyLabeling 的 YOLOv8 配置](https://github.com/CVHub520/X-AnyLabeling/blob/main/anylabeling/configs/auto_labeling/yolov8n.yaml)填写类别顺序，再通过[加载自定义模型](https://github.com/CVHub520/X-AnyLabeling/blob/main/docs/zh_cn/custom_model.md)选择这个 YAML 文件。这里的两个阈值用于初次试跑，需结合验证集调整。

```yaml
type: yolov8
name: helmet-yolov8n
provider: Ultralytics
display_name: Helmet YOLOv8n
model_path: best.onnx
conf_threshold: 0.25
iou_threshold: 0.45
classes: [hat, person]
```

<figure>
  <a href="assets/images/yolov8/annotation-review.jpg" target="_blank" rel="noopener" aria-label="查看图 6 原图（新窗口）"><img src="assets/images/yolov8/annotation-review.jpg" width="1200" height="644" loading="lazy" decoding="async" alt="X-AnyLabeling 显示公交车和四个行人的预标注框，左侧边缘有一名行人仅部分入镜"></a>
  <figcaption>图 6　X-AnyLabeling 预标注界面。这里使用内置通用模型演示图 1 的街景，注意检查左侧边缘只露出一部分的行人。</figcaption>
</figure>

选一张同时有戴帽与未戴帽目标的非方形图片，保留人工框，在副本上比较 PyTorch、ONNX 和标注工具的输出。先统一缩放、补边、阈值与 NMS 设置，然后依次检查三类现象。

- **位置正确，类别恰好互换。** 并排查看训练时的 `names`、权重中的类别表和标注工具的 `classes`。用同一目标核对数字编号和显示名称。
- **所有框都沿一个方向平移。** 核对等比缩放后的补边。1920 × 1080 的图缩到 640 × 360，再居中补成 640 × 640，上下各补 140 像素。输入坐标 `y = 200` 应还原成原图的 `(200 − 140) × 3 = 180`，直接乘 3 会偏移 420 像素。
- **远处目标经常消失。** 同时查看阈值过滤前的分数和人工真值。低分框被过滤、相邻框被 NMS 合并、模型没有给出可用候选，这三种情况需要分别记录。

最后，隐藏预测框再扫一遍整张图。只盯着模型已经画出的框，最容易漏掉它从来没有发现的目标。每批记录新增框、删除框、改类数和每图复核时间。将复核后的样本加入训练集，保持验证集和测试集独立，下一轮才有依据判断模型是否真正节省了标注时间。

<p class="vision-credit">图 1–6 选自原始目标检测技术笔记。算例用于说明坐标和张量的换算，实验部分给出对照设计，未报告实测精度。<a href="#note-yolov8-object-detection">返回笔记开头</a></p>

</article>
