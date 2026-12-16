# Project Leap Cell Counting

[English](README.md) · [Project Leap 主站](https://dingchengwang.github.io/Project-Leap/zh/)

**细胞计数模块（Cell Counting）v1.0.1** 用于在多通道荧光 TIFF 图像中定位星形胶质细胞并计数。模块通过 DAPI 定位细胞核，并利用用户指定的独立辅助通道检测胞体、评估核周荧光信号。如果多个细胞在投影图中重叠，可以逐层查看原始 Z 切片，核对它们的位置。

审核时可以补加遗漏细胞、合并重复记录或删除错误检测。每次确认计数后，Project Leap 都会保存带编号的叠加图、逐细胞 CSV 表格和会话记录。**如需继续审核，请保留内部会话图像。** 如需逐层查看原图或重新分析，还要保留原始 TIFF。

[使用指南](docs/guide.zh.md)以 **Project Leap v1.0.1** 的界面为例。模块更新内容见[版本记录](CHANGELOG.md)。

<!-- leap-media:start counting-input-overview -->
<a href="docs/images/counting-input-overview.png"><img src="docs/images/counting-input-overview.png" alt="输入界面显示已导入的图像和通道设置。" width="960"></a>

*输入界面显示已导入的图像和通道设置。*
<!-- leap-media:end counting-input-overview -->

## 使用模块

请在配备 Apple 芯片、运行 macOS 27 或更高版本的 Mac 上下载并安装 [Project Leap](https://dingchengwang.github.io/Project-Leap/zh/downloads/)。

- 首次安装时，打开“**功能与维护**”，在“**细胞计数**”下点击“**安装分析模块**”。待界面显示“**模块已就绪**”后，从侧边栏打开“**细胞计数**”。
- 如果已安装模块，请进入“**设置 → 软件更新 → 检查更新**”。新版本在 GitHub 发布后，还需加入 Project Leap 的更新目录，才能通过软件在线安装或更新。

[使用指南](docs/guide.zh.md)介绍如何设置通道、审核计数和解读结果文件。[计数方法](docs/methods.zh.md)说明如何定位细胞核与胞体、判断两者的对应关系并统计已接受的记录。字段定义和文件格式见[细胞记录与标签文件](docs/prototype-d/CELL_IDENTITY.md)。

## 源码与许可

计数引擎位于 [`engine/leap_cell_counting`](engine/leap_cell_counting)，[`native/counting_stats.c`](native/counting_stats.c) 负责原图统计。桌面界面、模块安装及结果编辑器属于 [Project Leap 主软件](https://github.com/DingchengWang/Project-Leap)。

Project Leap 原创代码采用 [Apache-2.0](LICENSE) 许可，署名见 [NOTICE](NOTICE)。第三方软件和模型权重保留各自许可。固定模型来源为 [MouseLand 的 Cellpose 项目](https://github.com/MouseLand/cellpose)及其[官方 `cpsam_v2` 模型](https://huggingface.co/mouseland/cellpose-sam/blob/main/cpsam_v2)；来源与署名见主软件的[第三方声明](https://github.com/DingchengWang/Project-Leap/blob/main/THIRD_PARTY_NOTICES.md)。
