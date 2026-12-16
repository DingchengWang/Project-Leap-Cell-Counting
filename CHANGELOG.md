# Cell Counting release history / 细胞计数模块版本记录

## 1.0.1

Cell Counting now calculates the number of pixels in each image block once per scan and reuses those counts across planes of the same size. It skips unnecessary padding when combining blocks and reuses plane indices, mask areas, and membership masks during 3D nuclear recovery. Nuclear recovery and cell body detection skip the check for NaN and infinity on integer arrays.

See [Counting methods](docs/methods.en.md).

### 中文说明

扫描图像时，模块只需为相同尺寸的切片计算一次各分块的像素数。合并分块时，模块会跳过不必要的补边操作。在恢复细胞核的三维范围时，模块会复用已确定的切片索引、掩膜面积和像素归属信息。恢复细胞核和检测胞体时，模块还会跳过对整数数组中 NaN 和无穷值的检查。

详见[计数方法](docs/methods.zh.md)。

## 1.0.0

The [first release](https://github.com/DingchengWang/Project-Leap-Cell-Counting/releases/tag/v1.0.0) introduced cell localization, interactive review across Z planes, and export of confirmed counts, numbered overlays, and session records.

[首个版本](https://github.com/DingchengWang/Project-Leap-Cell-Counting/releases/tag/v1.0.0)提供细胞空间定位、逐层审核和计数确认功能，可导出计数表、编号叠加图和会话记录。
