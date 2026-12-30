# Digits Lab · 手写数字识别实验室

[下载完整项目](https://github.com/yjhaaabbbccc456-svg/digits-lab/archive/refs/heads/main.zip)　[片头视频](docs/intro.mp4)　[中期报告](docs/report.pdf)　[四模型逐图预测](results/studio.csv)　[扰动测试](results/stress.csv)

**解压后双击 `docs/studio.html`，用鼠标或触控笔写一个数字。** 四个模型会同时给出判断。所有计算都在浏览器中完成，手写轨迹和挑战记录只保留在当前页面。演示无需联网或安装 Python。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/intro.png">
  <img src="docs/intro.webp" width="100%" alt="3,250 个粒子汇成手写数字 8，像素转成高度图并按行展开，神经网络给出预测后进入识别台。">
</picture>

片头使用测试图 #654，选取了四个模型都能认出的 8。灰度矩阵、64 维输入、两层 ReLU 激活和十类 Softmax 输出均由真实样本与参数计算。粒子、光脉冲和标志为原理示意。为看清网络，默认每个节点只画绝对权重最大的三条入边。选中节点可查看所有入边和偏置。系统开启减少动态效果时自动跳过片头，也可以随时手动回看。

## 为什么同一个 9 会有三种答案

点击「分歧样本」打开 #69。标签是 **9**，三个近邻中有两张投给 **4**，线性 SVM 选 **8**，随机森林和神经网络都选 **7**。四个模型都猜错了。切到「近邻」可以逐格查看距离，切到「训练」可以拖动轮次查看网络从第 1 轮到第 48 轮如何改变判断。

- **人机挑战**　试着把 9 的圈留个缺口，先看四个模型的答案，再选自己原本想写的数字。系统锁定本轮笔迹和扰动，逐个判分。选「下一轮」继续，或导出当前输入、标签和完整的十类分布。自报标签的挑战分数只描述现场表现。
- **从笔迹到输入**　画板把 128 × 128 的笔迹按 16 × 16 分块求平均，得到 8 × 8 灰度图。点击「演示预处理」或「回放」，对照左下角的实时矩阵。切到「3D 高度」后拖动图形旋转视角。
- **特征空间**　PCA 用 1,437 张训练图拟合，前三个主成分共解释 40.20% 的方差。白色十字跟随当前输入，彩点是训练图。投影重叠的两个点在原始 64 维空间里也可能相隔很远。
- **课堂演示**　点击右上角「全屏」。从错例库任选一张有模型判错的图，再看扰动前后的变化。24 张错例按测试图编号去重，包含只有一个模型判错的情形。

## 字写小一点，哪个模型最受影响

四个模型沿用报告的[分层划分](results/split.csv)，训练只用原图。360 张测试图保持同一顺序，每次只改变一个条件。表中数字是各模型**答对的张数**，括号内是原图准确率。

| 输入条件 | 3 近邻 | 线性 SVM | 随机森林 | 神经网络 |
| --- | ---: | ---: | ---: | ---: |
| 原图 | 355（98.61%） | 348（96.67%） | 345（95.83%） | 350（97.22%） |
| 顺时针旋转 15° | 323 | 277 | 287 | 274 |
| 缩小到 80% | 271 | 117 | 258 | 180 |
| 高斯模糊 σ = 0.8 像素 | 336 | 266 | 237 | 292 |
| 均匀噪声 ±4 级 | 353 | 338 | 322 | 328 |

在「扰动」页点「清除扰动」，只把缩放调到 80%，再点「测 360 张」。线性 SVM 少答对了 231 张，3 近邻少答对了 84 张。缩小时，原本落在图像边缘的笔画会往中心移动，双线性插值也会改变笔画灰度。这个对照同时改变了笔画位置和清晰度，无法单独归因于其中一项。

旋转和缩放以图像中心为原点，边界补零，最后裁到 0～16 并四舍五入。批量噪声种子为 42 加原图编号，每张图的四个模型收到相同的像素。大幅扰动可能改变人眼读出的数字，批量评估仍沿用原标签。表中结果只适用于这次划分和给定强度。

**如何解读预测条**　KNN 按原灰度计算平方欧氏距离，显示三票中的得票占比。其余模型把灰度除以 16。线性 SVM 在训练集内部用五折交叉验证做 sigmoid 校准。随机森林平均 48 棵树的叶节点类别分布。神经网络采用 64 → 24 → 16 → 10 的全连接结构，显示 Softmax 概率。四种数值来源不同，直接比较高低容易误判。

### 复现实验室

已有的 [studio.html](docs/studio.html) 内嵌了训练图、模型参数和 48 轮训练快照。若要重建，请用 Python 3.12 和 Node.js 18 或更新版本在仓库根目录运行。

```bash
python -m pip install -r requirements.txt
python build_studio.py
node benchmark_studio.js
python -m unittest discover -v
```

[训练与导出](build_studio.py) 使用固定种子 42。神经网络用 Adam 更新参数，批大小 64，学习率 0.005。训练曲线记录每轮结束时在训练集上重算的交叉熵与准确率。右侧模型卡片始终显示最终参数的预测。[浏览器推理](inference.js) 与[批量实验](benchmark_studio.js) 共享实现。[测试](test_studio.py) 逐图核对四个模型的类别与完整分布、近邻编号和 PCA 坐标，并根据 48 份权重独立重算训练曲线。未安装 Node.js 时会跳过 JavaScript 核对。

可选的[片头渲染脚本](render_intro.py) 复用离线页面的绘图函数。安装 Pillow、Playwright 和 FFmpeg，运行 `python -m playwright install chromium`，随后运行 `python render_intro.py`。中文字体会影响字幕外观。

---

## 中期报告 · 平移一格对手写数字识别的影响

[下载实验与离线演示](https://github.com/yjhaaabbbccc456-svg/digits-lab/archive/refs/heads/main.zip)　[20 秒动画](docs/motion/demo.mp4)　[七页报告](docs/report.pdf)　[六图解读](results/figures/README.md)　[逐图预测](results/extension_predictions.csv)　[五折验证](results/extension_validation.csv)　[实测耗时](docs/search_benchmark.txt)

**解压后双击打开 [docs/lab.html](docs/lab.html)**。页面支持手写输入，也能从 360 张测试图中任选一张。用方向键或九宫格移动数字，点击近邻可查看逐格平方差。演示可离线运行，无需安装 Python。

同一张手写的 0，向左挪一格，普通 3 近邻把它认作 2。向右挪一格，答案又变成了 6。两次都没有裁掉笔画。这个项目用 scikit-learn 内置的 1,797 张数字图，检验位置偏差如何影响识别，以及怎样通过平移增强、候选筛选与矩阵检索来控制误差与检索开销。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/motion/shift-vote.png">
  <img src="docs/motion/shift-vote.webp" width="100%" alt="样本 140 的真实数字是 0。普通 3 近邻在左移、原图、右移时依次判为 2、0、6，四向增强后三次都认出 0。">
</picture>

[查看五个位置的静态对照](results/figures/fig1.svg)　[查看近邻投票记录](results/predictions.csv)　[动画生成方法](docs/motion/README.md)

## 试试这四个位置

[交互演示](docs/lab.html) 顶部的四个按钮会切到下表对应的样本、方向和两种方法。最后一列是两种方法各自的预测。下方准确率按每个方向的 360 张测试图计算，不包括手绘输入。

| 按钮 | 测试图与位置 | 对照方法 | 预测变化 |
| --- | --- | --- | --- |
| 移位误判 | #140，数字 0 左移 | 普通 → 四向增强 | 2 → 0 |
| 增强反例 | #69，数字 9 右移 | 普通 → 四向增强 | 9 → 4 |
| 斜向平移 | #966，数字 4 右上移 | 四向 → 八向增强 | 9 → 4 |
| 漏掉近邻 | #966，数字 4 原图 | 筛三组 → 完整九组 | 9 → 4 |

对照前两行，四向增强在 1,440 次横纵平移预测中[纠正 498 次，也引入了 1 次新错误](results/paired_changes.csv)。在后两行里，同一张 4 遇到两种不同的问题。右上移时训练库缺少斜向副本，而在原图位置，筛选步骤漏掉了原图组。

## 主要结果

先按数字分层划分 1,437 张训练原图和 360 张测试原图，再在各自集合内生成平移图。下表按各方向的全部测试图计算准确率，八向全对只统计 8 个平移版本均预测正确的原图数。

| 训练和检索方法 | 每图距离次数 | 横纵准确率 | 斜向准确率 | 八向全对 |
| --- | ---: | ---: | ---: | ---: |
| 原图加横纵四向 | 7,185 | 98.47% | 72.85% | 136 / 360 |
| 原图加四个斜向 | 7,185 | 79.65% | 98.33% | 198 / 360 |
| 原图加八向，完整搜索 | 12,933 | 98.47% | 98.26% | 352 / 360 |
| 原图加八向，只搜最近三组 | 4,320 | 98.26% | 98.26% | 349 / 360 |

## 精确检索怎样避免漏掉近邻

在 360 张测试图的 9 个位置上共做 3,240 次预测。只查平均图最接近的三组会多错 6 次，涉及 75、751、966 三个编号的原图与左移图。以样本 966 为例，筛选时排除了原图组。这一组中距离最近的三个 4 比筛选后留下的三个 9 都近。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/motion/exact-search.png">
  <img src="docs/motion/exact-search.webp" width="100%" alt="样本 966 只查三组时被三票判为 9，最近平方距离为 695。查全部九组后找到三个更近的 4，最近平方距离为 263。">
</picture>

[并排查看两组近邻](results/figures/fig6.svg)　[核对 6 次投票变化](results/changed_votes.csv)

[矩阵检索实现](exact_knn.py) 仍然比较全部 12,933 张训练图。预存每张训练图的平方范数，按 96 张一批计算内积，返回头三个近邻及完整平方距离。逐行重复取最小值，等距时取较早的训练索引。返回值按距离及训练库顺序排序。3 近邻投票规则保持不变。

| 计算方式 | 搜索范围 | 整批耗时中位数（毫秒） | 综合准确率 | 错判次数 |
| --- | --- | ---: | ---: | ---: |
| 直接平方差 | 完整九组 | 2,978.35 | 98.40% | 52 |
| 直接平方差 | 最近三组 | 955.46 | 98.21% | 58 |
| 双精度矩阵 | 完整九组 | 328.59 | 98.40% | 52 |
| 单精度矩阵 | 最近三组 | 177.19 | 98.21% | 58 |
| 单精度矩阵 | 完整九组 | **170.82** | **98.40%** | **52** |

测量环境为 Linux x86_64、Python 3.12.16、NumPy 2.3.5、OpenBLAS 0.3.30，数值库单线程。预热后测 10 轮，轮换执行顺序，计时含投票与候选动态组装，固定索引在计时前构建。硬件、系统负载和批量大小都会影响结果。两种单精度方法的耗时区间重叠，选择完整检索是为了保留全部近邻。

输入特征只支持本项目 0 到 16 之间的整数，维数为 64 或 100。此处单精度对整数运算足够精确，任意连续特征不在该保证范围内。每批主分数矩阵约 4.74 MiB，未计入各类输入、临时数组和训练索引。

[检索核对记录](results/exact_audit.csv) 包括留出测试集（fold 0）和训练集内五折验证（fold 1 到 5），共 16,173 次查询、48,519 条近邻记录。单、双精度矩阵法各自的编号、顺序、平方距离及标签与直接计算一致。测试集上 59 次查询的第三与第四名等距。[六处投票差异](results/changed_votes.csv) 列出了近邻编号、组别、标签与距离。

追加实验沿用最初测试集，适合比较同一批样本的表现。分层划分未按书写者隔离，无法直接推断新书写者的表现。仓库报告不含姓名、班级和学号。

## 快速演示

### 浏览器如何计算

网页使用 [split.csv](results/split.csv) 的固定划分，只用 1,437 张训练原图生成九组训练图。每次更换样本或位置，页面对 12,933 张训练图各算一次平方距离，每组保留最近三张。一个样本若排在本组第四或更后面，在包含该组的候选集里至少有三张排在它前面，因此不会进入全局前三。等距时沿用训练库顺序。

四种方法共享组内结果。分开逐项计算需要 1,437 + 7,185 + 4,311 + 12,933 = 25,866 次图像距离计算，共享后减少一半。两种方案都另算九次组均值距离。这里比较的是同时显示多种方法所需的计算量，单种方法的计时见上表。

[build_lab.py](build_lab.py) 从 scikit-learn、划分表和逐图记录重建页面里的数据块。更新实验后运行以下命令。完整的跨语言测试还需要 Node.js 18 或更高版本，未安装时自动跳过该项。

```sh
python build_lab.py
python -m unittest -v test_lab
```

[test_lab.py](test_lab.py) 逐项核对 360 张图 × 9 个位置 × 4 种方法的 12,960 次预测。普通和四向模型还逐票核对来源编号、位置、标签和平方距离。三组及九组检索的逐票对照覆盖 [6 处预测变化](results/changed_votes.csv)。

### 命令行查看近邻

安装依赖后在项目目录运行以下命令，可逐张查看两种检索的三张近邻、标签和平方距离。

```sh
python demo.py --id 966 --direction orig
python demo.py --id 75 --direction left
```

## 复现实验

使用 Python 3.12，在本目录依次执行下列命令。建议使用虚拟环境。重新运行会更新 results 下的同名文件，报告保留本次实验记录。

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py
python extension.py
python verify_exact.py
python figures.py
python check.py
python check_extension.py
python compare_search.py --rounds 10
```

数据随 scikit-learn 安装，运行无需联网。快速单元测试可直接使用仓库中已有的结果。两份独立检查程序采用内积展开和稳定全排序复算 12,960 次原始预测及 25,920 次追加预测。运行时请保留 Python 的断言功能。计时脚本每轮轮换顺序，预热后测量整批耗时，先校验预测一致性再输出各轮结果。

旧版的 benchmark.py 和 docs/benchmark.txt 保留早期六轮实验，仅用作历史对照。当前报告表 5 采用 compare_search.py 同场重测的五种方法，原始记录见 docs/search_benchmark.txt。

## 追加实验对应文件

- [extension.py](extension.py) 实现八向增强、10 × 10 补边对照和基于平均图的候选筛选。k 固定为 3。
- [extension_counts.csv](results/extension_counts.csv) 对应报告表 3、表 4。border 为 0 时画布为 8 × 8，为 1 时先补一圈零。orig 分母 360，axis 和 diag 各 1,440，whole 为含原图的 3,240 次预测，all8 分母 360。
- [extension_folds.csv](results/extension_folds.csv) 记录每折正确次数，[extension_validation.csv](results/extension_validation.csv) 记录各折准确率的算术平均和样本标准差。折内重新构建训练库与平均图。
- [extension_predictions.csv](results/extension_predictions.csv) 按原图编号和方向逐行记录结果。axial、diagonal、eight 分别是横纵、斜向和八向增强，top1 与 top3 使用平均图筛选位置，带 padded 后缀的列为补边结果。

## 基础实验对应文件

- split.csv 记录每张原图的零起始编号、类别和训练或测试归属。主实验随机种子为 42，按类别分层。划分的单位始终是原图。
- validation_folds.csv 和 validation_summary.csv 对应表 1。每行的 clean 和 shifted 是 0 至 1 之间的比例。五折按折等权平均，shifted_sd 为五折准确率的样本标准差。固定 k 为 3，其他 k 只在训练集内作敏感性分析。
- test_counts.csv 对应图 2、表 2 和图 5。每个单方向的分母是 360。左右和上下各用 720 作分母，四向总计和斜向总计各用 1440 作分母。all4 是四个水平或垂直方向均预测正确的原图数。
- predictions.csv 每行对应一个原图编号和一个测试方向。true 是真实标签，removed 是变换损失的像素计数之和。basic、horizontal、vertical 和 axial 分别是普通、左右增强、上下增强、四向增强的预测。后面的列按模型和排名给出邻居源编号、训练变换、标签、平方距离。查找 id=140、direction=left 或 id=69、direction=right，可以逐项还原图 3。
- 方向缩写 orig 为原图，left、right、up、down 分别是左、右、上、下，ul、ur、dl、dr 依次是左上、右上、左下、右下。
- paired_changes.csv 比较普通与四向增强模型。fixed 为错改对，broken 为对改错，gain、lo、hi 的单位是比例，乘以 100 即为百分点。按原图进行配对自助抽样，随机种子 2026，重复 10000 次。未重新训练模型。
- confusion_basic.csv 和 confusion_axial.csv 是四向平移的混淆矩阵。行是真实数字，列是预测数字，均按 0 到 9 排列，无表头。per_digit.csv 每类的 n 减去 correct 即为图 4 的错误次数。
- environment.json 记录版本、随机种子和样本数量。figures 目录保存六幅图。

## 讨论时容易混淆的地方

1. 64 个特征来自 8 × 8 分块图。这里的一格相当于原始 32 × 32 二值图中四个像素的宽度或高度。
2. 原图准确率和四向准确率的分母不同。65 和 353 统计的是四个方向全对的原图数，921 和 1418 统计的是四个方向合在一起的正确预测次数。
3. 增强后准确率提高了 497 / 1440，即 34.51 个百分点。498 次纠正中有一次净收益被新增的错判抵消。样本 69 是发生新增错判的样本。
4. 斜向测试中，移动距离和裁切方式也变了，不能只凭这组结果判断方向是降低准确率的唯一原因。

## 数据来源和许可

E. Alpaydin 与 C. Kaynak，Optical Recognition of Handwritten Digits，1998，UCI Machine Learning Repository。https://doi.org/10.24432/C50P49

数据许可为 CC BY 4.0，https://creativecommons.org/licenses/by/4.0/ 。图像来自 scikit-learn 收录的 UCI 测试子集。本实验重新划分该子集，对部分图像做平移、裁切、补零和灰度显示。该实验与 UCI 原始训练及测试划分的成绩不可直接比较。

- https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
- https://scikit-learn.org/stable/modules/neighbors.html
