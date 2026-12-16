# Cell Counting release history / 细胞计数模块版本记录

## 1.0.1

Cell Counting now calculates the number of pixels in each image block once per scan and reuses those counts across planes of the same size. It skips unnecessary padding when combining blocks and reuses plane indices, mask areas, and membership masks during 3D nuclear recovery. Nuclear recovery and cell body detection skip the check for NaN and infinity on integer arrays and retain it on floating-point arrays.

The model, detection thresholds, rules for associating nuclei with cell bodies, and criteria for including cells in the count are unchanged. See [Counting methods](docs/methods.en.md).

细胞计数模块在每次扫描中只计算一次各图像分块的像素数，尺寸相同的切片可复用这些数值。合并分块时，模块会跳过不必要的补边操作。在恢复细胞核的三维范围时，模块会复用已确定的切片索引、掩膜面积和像素归属信息。恢复细胞核和检测胞体时，对整数数组跳过 NaN 和无穷值检查，对浮点数组仍执行该项检查。

本版沿用原有模型、检测阈值、细胞核与胞体的关联规则及计数标准。详见[计数方法](docs/methods.zh.md)。

## 1.0.0

The [first release](https://github.com/DingchengWang/Project-Leap-Cell-Counting/releases/tag/v1.0.0) introduced cell localization, interactive review across Z planes, and export of confirmed counts, numbered overlays, and session records.

[首个版本](https://github.com/DingchengWang/Project-Leap-Cell-Counting/releases/tag/v1.0.0)提供细胞空间定位、逐层审核和计数确认功能，可导出计数表、编号叠加图和会话记录。
