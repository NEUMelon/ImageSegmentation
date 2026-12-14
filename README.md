# 基于相对暗度特征与双阈值连通筛选的路面裂缝分割方法

Python / NumPy / OpenCV，单张灰度图输入，二值掩码输出。

一块路面上同时有零碎暗纹和细长裂缝。按长度清除暗纹时，几处偏浅的像素可能把一条裂缝截成几截，导致本来明显的部分也被删掉。这个项目将区域跨度判断和像素保留分开，用相对暗度提取暗线，再用八连通域、强阈值和局部对比度筛选。主要实验证据来自原图。模拟明暗变化只用于附加测试。

代码不训练模型、不加载权重。DeepCrack 指 Liu 等人发布的**图像和像素标注**。所有表格由本项目在相同输入上测得，未抄录其他论文的性能。

## 快速运行

推荐 Python 3.9–3.12，实测版本为 3.9.18。默认示例是由解析曲线生成的合成图，适合离线检查环境。运行图形界面还需系统提供 Tk。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py --light original
python viewer.py
```

处理自己的照片，可将下面的文件名换成路径。含空格的路径请加引号。

```bash
python demo.py "surface.jpg" --light original --out outputs/photo
python viewer.py "surface.jpg"
```

- 在 `outputs/photo` 查看 `11_mask.png`、`12_overlay.png` 和中间特征图。白色为裂缝，青色为预测叠加。稠密度和动态阈值仅在保存为 PNG 时映射至 8 位。
- `--light step` 将灰度图左半幅乘 0.4 后四舍五入。输入已经有阴影时通常使用 `original`。默认 `--method staged`，可切换 `--method first` 复现初版。默认跨度为 70 像素，目标尺度改变时应重新检查这一假设。
- `python audit.py` 仅用标准库核验已归档的逐图计数、全部 IoU 均值、胜平负和面板间的一致性，无需下载数据。

图形界面默认保留原图亮度，按行查看输入、相对暗度、弱阈值连通域、严格筛选、分阶段筛选与叠加结果。点击「保存掩码」保存第二行中间的分阶段结果。

### 从 Python 调用

```python
from crackseg import staged, staged_trace
from crackseg.data import read_gray, save_png

gray = read_gray("surface.jpg")
mask = staged(gray)                   # bool 数组，与原图同尺寸
save_png("outputs/mask.png", mask)
details = staged_trace(gray)          # 可查看 dark、bright、path、support 等
```

## 算法

首先做 5×5、σ=1 的高斯平滑，得到 I。B 为 61×61 中值背景。D 是相对暗度，H 是反极性亮响应，两者在 8 位图上取整。

```text
D = 255 max(B-I,0) / max(B,1)
H = 255 max(I-B,0) / max(I,1)
t = Otsu(D)                q = Q95(H)
S = 长边至少 70 像素的八连通域(D > 0.8t)
A = D > max(t,q)
P = D 在 21×21 椭圆邻域中的最大值
ρ = A 在 21×21 方窗中的占比
C = 0.5 P (1-0.5ρ) min(1,2q/max(t,1))
M = S ∩ A ∩ {D ≥ C}
```

连通域的长边取外接矩形宽、高的较大值。S 提供路径证据，A 决定输出候选，C 用于弱化局部灰晕。低响应像素可以串联两个短区间，仍然不会被直接涂入掩码。该方法不能保证最终掩码不断裂。q 与占比是经验量，不具备噪声上界或真实宽度的统计保证。

## 主要结果

表中为逐图裂缝 IoU 的算术平均值（%）。全局大津、Sauvola、黑帽和 Frangi 为相同高斯预处理及跨度筛选下的算子对照。Frangi 是本项目的二维实现。初版为 `full`，分阶段筛选为 `staged`。

| 方法 | CrackForest 96 原图 | DeepCrack 237 原图 |
|---|---:|---:|
| 全局大津 | 4.58 | 44.09 |
| Sauvola | 8.31 | 66.58 |
| 黑帽 21 | 11.81 | 51.95 |
| Frangi | 37.49 | 56.50 |
| 均值相对校正 | 36.10 | 63.72 |
| 中值相对校正 | 35.28 | 66.52 |
| 初版 | 35.23 | 66.77 |
| 分阶段筛选 | 40.58 | 67.83 |

### 同一张原图上的连通判定

以 CrackForest 的 066 图为例，像素 (386, 157) 的相对暗度为 62，超过输出阈值 20。严格二值化后它所在的连通域外接框只有 19×55 像素，达不到 70 的最小跨度。让响应超过 13.6 的点都参与连通后，外接框变成 406×320，原来的高响应像素就可以留下。输出时仍检查强阈值和局部峰值。图像只用于分析，没有改动亮度。

在 96 张原图上，固定最终轮廓，先用严格阈值判断跨度得到 35.36%，仅用大津阈值得到 40.68%，取大津阈值的 0.8 倍得到 40.58%。最后一种相对第一种在 57 张图上改善，4 张不变，35 张变差，差值中位数为 +1.46 个百分点。保留分阶段路径、把修边简化为 0.35 倍局部峰值还可达到 41.07%。这批图的结果支持分开判断，不足以说明 0.8 最优或复杂修边必需。

[逐图配对表](results/diagnosis/road_pairs.csv) 为事后分析。以下第一条命令只需归档，第二条还会用原图重跑 96 张图的五种判据，核对 480 组像素计数及第 066 张图的像素轨迹。

```bash
python road_audit.py
python road_audit.py --images data/CrackForest-dataset
```

### 附加的光照变化实验

强光照变化下，主要贡献来自中值背景与相对暗度。以 237 张图为例，人工明暗边界两侧共 60 列内的背景误检率从均值相对校正的 25.78% 降至分阶段筛选的 0.88%。这是合成的乘性干预。不能据此声称消除了所有真实阴影。

### 固定第二轮方案后评测的新图

| 图像来源 | 张数 | 初版 | 分阶段筛选 | 刚性跨度按短边缩放 | 黑帽 21 |
|---|---:|---:|---:|---:|---:|
| UAV-CrackX ×4 | 400 | 3.56 | 8.09 | 8.20 | 12.99 |
| UAV-CrackX ×8 | 400 | 3.59 | 9.71 | 9.85 | 14.21 |
| UAV-CrackX ×16 | 400 | 7.26 | 15.23 | 15.45 | 18.46 |
| DIMEC v1 | 344 | 52.81 | 55.73 | 68.01 | 59.99 |
| DIMEC v2 | 227 | 61.01 | 64.50 | 75.42 | 62.96 |

以上为原图。分阶段筛选相对初版在五组上均有改善。无人机图的绝对 IoU 仍低，黑帽、简单重建或闭运算在多个条件下更好。96×96 图块对固定跨度尤其敏感。缩放对照只改变跨度，未替换主结果。请参阅 [逐条件全表](results/stage2/summary.csv)、[配对区间与胜平负](results/stage2/paired.csv)、[事后强对照](results/diagnosis/summary.csv)。

## 复现实验

原始图像及标注不在本仓库中。请先了解下方各来源的用途限制。下载脚本校验归档 SHA-256 及提取路径。数据已在本地时可使用 `--cache` 指向放有 deep.zip、cf.zip、uav.zip、bridge1.zip、bridge2.zip 的目录。服务器若重新生成 ZIP，散列可能不同，此时先核实来源和逐图清单。

```bash
python fetch_data.py
python demo.py data/DeepCrack/dataset/test_img/11129.jpg --light original --out outputs/case11129
python evaluate.py --workers 4
python summarize.py --dir outputs/evaluation
python extension.py --workers 4
python diagnose.py --workers 4
python benchmark.py
```

只复现第一轮可用 `python fetch_data.py --sets deep cf`。仅提取 DeepCrack 时，可运行 `python evaluate.py --splits dev hold test`。全部评测保留原始尺寸，默认写入 `outputs/`，与仓库内的 `results/` 分离。未用公开评测的标注拟合模型。

### 结果文件怎么读

1. [第一轮](PROTOCOL.md) 的 `results/counts.csv.gz` 有 58,157 行，含开发和参数敏感性结果。60 张开发图来自训练目录。106 张与开发及测试图的文件名前缀不交叉。237 张官方测试图曾用于先导实验，另报剔除与训练目录同前缀样本后的 218 张。
2. [第二轮](EXTENSION.md) 的 `results/stage2/` 有 137,520 行，覆盖 2,292 张输入、2 种光照与 30 个方法或变体。第一轮数据只作已知面板复查。新数据为 UAV-CrackX 公开有标注图片与 DIMEC 两个 test 子集。两桥面版本单独展示。
3. `results/diagnosis/` 有 72,969 行事后机制分析。比较先后顺序、闭运算、缩短跨度、双阈值重建和亮度扫描。`increments.csv` 记录仅改变支撑域时增加的真阳性、假阳性像素。三次计算有重复对照，行数不能用作样本量。
4. `summary.csv` 的指标均以百分数存储，`paired.csv` 为当前参照方法减去指定方法的百分点差，按图像命名前缀或原帧编码成组抽样 10,000 次，种子 20261214。相同前缀只是代理，不能保证物理场景独立。每个区间单独解释，未校正多重比较。
5. `counts.csv.gz` 可直接用 Python gzip + csv 读取。每行包含拆分、ID、分组、光照、方法、TP/FP/FN 及中央 60 列误检数和背景总数。按 split + id 合并图像。不同目录中可能有同名图。
6. `results/timing.csv` 为开发图单线程 CPU 前向耗时，不含读盘和显示。各算法预热 5 次，对 60 张图轮换顺序各跑 3 遍。速度随平台而变。

### 来源

- [DeepCrack, Liu 等，2019](https://github.com/yhlleo/DeepCrack)，[论文](https://doi.org/10.1016/j.neucom.2019.01.036)。仅限非商业研究与教学。
- [CrackForest，Shi 等，2016](https://github.com/cuilimeng/CrackForest-dataset)，[论文](https://doi.org/10.1109/TITS.2016.2552248)。仅限非商业研究。主结果选标签恰为 1 和 2 的 96 幅，扩展结果把全部 118 幅中编号 2 作为前景，是自定义口径。
- [UAV-CrackX](https://github.com/SHAN-JH/UAV-CrackX-Datasets)，Shan 等，[2024](https://doi.org/10.1109/TITS.2024.3424525)、[2025](https://doi.org/10.1016/j.autcon.2025.106141)。使用公开训练图做外部迁移检验，未参加竞赛。
- [DIMEC](https://github.com/jedota/Crack_Database)，[Lopez Droguett 等，2022](https://doi.org/10.1177/1748006X20965111)。使用仓库 v1_s1 与 v2_s1 中的 test，限研究用途。
- 算法背景：[Otsu](https://doi.org/10.1109/TSMC.1979.4310076)、[Sauvola 与 Pietikäinen](https://doi.org/10.1016/S0031-3203%2899%2900055-2)、[Frangi 等](https://doi.org/10.1007/BFb0056195)、[Fujita 与 Hamamoto](https://doi.org/10.1007/s00138-009-0244-5)、[Wang 等](https://doi.org/10.1016/j.conbuildmat.2020.121885)、[Canny](https://doi.org/10.1109/TPAMI.1986.4767851)。

本项目服务于课程研究与算法演示。不能仅凭二值掩码判断结构安全状况或换算真实裂缝宽度。