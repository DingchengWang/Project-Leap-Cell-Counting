# Project Leap Cell Counting

[中文](README_中文.md) · [Project Leap website](https://dingchengwang.github.io/Project-Leap/en/)

**Cell Counting v1.0.1** is a Project Leap module for locating and counting astrocytes in multichannel fluorescence TIFF images. The module uses DAPI to locate nuclei. In a separate support channel that you select, it detects cell bodies and assesses fluorescence around nuclei. In a Z-stack, you can inspect individual planes to distinguish cells that overlap in projection.

Review the proposed cells, add missed cells, merge duplicates, and remove incorrect detections. Each time you confirm a count, Project Leap saves a numbered overlay, a per-cell CSV table, and a session record. **Keep the session images if you want to resume review.** Keep the original TIFF to revisit individual Z planes or rerun the analysis.

The [user guide](docs/guide.en.md) shows the interface in **Project Leap v1.0.1**. The [changelog](CHANGELOG.md) describes what changed in the module.

<!-- leap-media:start counting-input-overview -->
<a href="docs/images/counting-input-overview.png"><img src="docs/images/counting-input-overview.png" alt="The input screen shows the imported image and its channel settings." width="960"></a>

*The input screen shows the imported image and its channel settings.*
<!-- leap-media:end counting-input-overview -->

## Use the module

[Download Project Leap](https://dingchengwang.github.io/Project-Leap/en/downloads/) for an **Apple Silicon Mac running macOS 27 or later**.

- To install the module, open **Modules & Maintenance**, find **Cell Counting**, and click **Install analysis module**. When **Module ready** appears, select **Cell Counting** in the sidebar.
- To update an installed module, go to **Settings → Software updates → Check for Updates**. New versions appear in the app once they enter its update catalog. A release may appear on GitHub first.

Use the [user guide](docs/guide.en.md) to set up channels, review detections, and interpret the output files. [Methods](docs/methods.en.md) explains how the module locates nuclei and cell bodies, associates them, and counts accepted records. See [Cell records and label files](docs/prototype-d/CELL_IDENTITY.md) for field definitions and file conventions.

## Source and licensing

The [counting engine](engine/leap_cell_counting) uses [`native/counting_stats.c`](native/counting_stats.c) to compute statistics from the source image. The desktop interface, module installation, and result editor belong to the [Project Leap application](https://github.com/DingchengWang/Project-Leap).

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the Apache 2.0 license and attribution of the original Project Leap code. Third-party software and model weights retain their own licenses. The fixed model comes from [MouseLand's Cellpose project](https://github.com/MouseLand/cellpose) and its [official `cpsam_v2` model source](https://huggingface.co/mouseland/cellpose-sam/blob/main/cpsam_v2). See the application's [third-party notices](https://github.com/DingchengWang/Project-Leap/blob/main/THIRD_PARTY_NOTICES.md) for sources and attribution.
