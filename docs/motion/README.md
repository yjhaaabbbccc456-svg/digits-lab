# 两段近邻投票动画

[两段合并短片](demo.mp4)　1200 × 600，30 帧/秒，20.5 秒。

第一段跟踪测试样本 140。它是一个两侧边界都留白的 0，左右各挪一列均不会裁掉笔画。蓝色一行使用原训练集，绿色一行使用原图和四个方向的平移副本。小图下的数字是邻居标签，最右边给出投票结果。运行时以每个位置对应的真实记录绘制，滑动过程只表示移动方向，模型只对整数格位置投票。

[循环动画](shift-vote.webp)　[首帧](shift-vote.png)　[五个位置对照](../../results/figures/fig1.svg)　[原始记录](../../results/predictions.csv)

第二段跟踪测试样本 966。九宫格中亮起的位置代表保留的训练组。只搜三组时，平均图筛掉了原图组。候选中最近的 9 的平方距离为 695，而被漏掉的三张 4 分别只有 263、427、454。搜索九组后，投票结果从 9 变回 4。两个画面对应同一张待测图。

[循环动画](exact-search.webp)　[首帧](exact-search.png)　[近邻对照](../../results/figures/fig6.svg)　[逐票记录](../../results/changed_votes.csv)

## 如何复现

在仓库根目录运行下列命令。实验数据随 scikit-learn 提供，动画直接使用已有的预测表，不需要重新训练。生成器会按图像编号重建每张近邻，复算平方距离和投票，再输出 1200 × 600 的无损 WebP 和 PNG 首帧。启用减少动态效果时，仓库首页会优先请求静态图。

```sh
python -m pip install -r requirements-motion.txt
python motion.py
python -m unittest -v test_motion
```

首次渲染请准备 Noto Sans CJK SC 常规和粗体。默认从 Linux 的 /usr/share/fonts/opentype/noto 目录读取 NotoSansCJK-Regular.ttc 和 NotoSansCJK-Bold.ttc，简体中文字面索引为 2。其他系统可用环境变量 DIGIT_FONT_REGULAR 和 DIGIT_FONT_BOLD 指向字体文件，用 DIGIT_FONT_INDEX 指定字体集索引。单字体的 .otf 或 .ttf 默认取 0。内置字体路径不存在时请先设置这两个变量。字体仅用于重新生成，直接播放不需要安装字体。

如需合并为一段可放入课件的 30 帧短片，请安装带 libx264 的 FFmpeg，再运行下列命令。

```sh
python motion.py --mp4 docs/motion/demo.mp4
```

数据来自 E. Alpaydin 和 C. Kaynak 的 [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)，以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权。动画对原始数据进行了平移、数值着色和近邻排序。
