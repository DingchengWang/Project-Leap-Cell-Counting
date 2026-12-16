# Cell Counting user guide

[中文](guide.zh.md) · [Methods](methods.en.md) · [Repository home](../README.md) · [Project Leap website](https://dingchengwang.github.io/Project-Leap/en/)

This guide covers **Cell Counting v1.0.1** and shows the English interface in **Project Leap v1.0.1**. The color picker and session image controls described below are features of the desktop app.

## Install or update Cell Counting

[Download Project Leap](https://dingchengwang.github.io/Project-Leap/en/downloads/) for an Apple Silicon Mac running macOS 27 or later. Under **Settings → Language & appearance → Interface language**, choose **English**, **Español**, or **中文**.

- For a new installation, open **Modules & Maintenance**, find **Cell Counting**, and click **Install analysis module**. Project Leap installs the shared analysis environment and model if needed. Wait for **Module ready**.
- For an installed module, choose **Settings → Software updates → Check for Updates**. The app offers versions listed in its update catalog. A release may appear on GitHub first.
- If the module needs repair, click **Check and Repair** on the Cell Counting card. The progress bar appears on that card only. Repair restores the installed version.

## Select an image and set up channels

1. Select **Cell Counting** in the sidebar. Click **Choose image…** or drag a multichannel `.tif` or `.tiff` into **Image import**. Use an unsigned 8-bit or 16-bit fluorescence image with DAPI and a separate support marker.
2. If the file contains multiple image series or time points, select the **Image series** and **Time point** to analyze.
3. Under **Analysis channels**, check the **DAPI counting channel**. If automatic detection leaves it blank or picks the wrong channel, select the correct source channel.
4. Choose a different **Support channel** and specify its **Support marker**. Select **eGFP**, **Biocytin**, or **ALDH1L1**, or choose **Custom** and enter a name. The module uses this signal to detect cell bodies and assess fluorescence around nuclei. See [Evidence scope](methods.en.md#evidence-scope) for the limits of marker validation.

<!-- leap-media:start counting-analysis-channels -->
<a href="images/counting-analysis-channels.png"><img src="images/counting-analysis-channels.png" alt="In this example, C1 is selected for DAPI and C2 for the Biocytin support signal." width="820"></a>

*In this example, C1 is selected for DAPI and C2 for the Biocytin support signal.*
<!-- leap-media:end counting-analysis-channels -->

### Choose display channels and colors

Under **Display channels and colors**, select at least one channel. Include both DAPI and the support channel if you want to compare them during review. In the editor, you can show or hide only the channels selected here.

Click a channel’s color swatch to open the macOS Colors panel. Pick a color or enter a hexadecimal code under **Color Sliders → RGB Sliders**, then confirm. Click **Reset** on the channel row to restore its default color. These colors affect the review image and the saved overlay. They do not affect automatic detection or counting.

<!-- leap-media:start counting-display-channels -->
<a href="images/counting-display-channels.png"><img src="images/counting-display-channels.png" alt="C1 and C2 are enabled for display, while C3 is disabled." width="820"></a>

*C1 and C2 are enabled for display, while C3 is disabled.*
<!-- leap-media:end counting-display-channels -->

The application automatically checks the image and calibration before running. Multiplane images need valid X/Y/Z values in micrometres and square XY sampling; true single-plane images need valid X/Y values. If the application reports missing or incompatible calibration, use a TIFF exported with the correct source metadata.

## Run and inspect the result

Click **Start automatic counting**. The application analyzes the selected image and opens the counting editor when it is ready. At this point the objects are available for review; the result has not yet been confirmed.

Select **MIP** to see the maximum-intensity projection of the stack. For a multiplane image, move the Z slider to inspect the original planes, numbered from 1 in the editor. Each plane shows markers for objects with a recorded position on that plane. The MIP shows all non-deleted objects. **Total Astrocyte: N** counts accepted, non-deleted cells across the entire session, regardless of which plane you are viewing.

Use **View run settings** to check the channel assignments and calibration. These settings are read-only. **Show labels** and **Label size** control the review display. The exported PNG always numbers the counted cells and sets the label size from the image dimensions.

Where cells overlap in the projection, compare the selected channels on the original Z planes to check their positions. Check whether each proposed object corresponds to a cell, whether two records belong to the same cell, and whether an unmarked cell should be added. A single cell can appear on several planes with the same count number. Pinch to zoom, scroll or drag to pan, and press **0** to fit the image to the window.

<!-- leap-media:start counting-review-views -->
<a href="images/counting-review-mip.png"><img src="images/counting-review-mip.png" alt="The MIP view shows accepted records and candidate objects awaiting review." width="960"></a>

*The MIP view shows accepted records and candidate objects awaiting review.*

<a href="images/counting-review-z-plane.png"><img src="images/counting-review-z-plane.png" alt="The editor shows Z plane 84 of 287, with a slider and channel switches for review." width="960"></a>

*The editor shows Z plane 84 of 287, with a slider and channel switches for review.*
<!-- leap-media:end counting-review-views -->

## Interpret the four labels

| Label | Appearance | Meaning in the editor | Included in total? |
|---|---|---|---|
| Astrocyte | Green numbered circle | Accepted cell record | Yes |
| High Likelihood | Amber diamond | Nuclear support passes the acceptance rule, with the algorithm's XY search-region boundary as the only remaining limitation | Only after acceptance |
| Unrecognized | Yellow point | Other review object | Only after acceptance |
| Neurons | Purple square | Excluded object | No, unless accepted manually |

These labels describe counting states. Assess biological cell identity from the staining and image evidence.

## Adjust the count

| Task | Action and result |
|---|---|
| Accept one High Likelihood object | Click it normally. The existing object immediately joins the count. |
| Select without accepting | Hold **Command** while clicking. This selects or deselects objects without changing their state; repeat to select several. |
| Accept Unrecognized or Neurons | Click to select the object, then click **Add to count**. |
| Accept several objects | Command-click the desired objects, then click **Add to count**. This accepts the selected review or excluded objects. |
| Add a missing cell | Press **A** or click **Add (A)**, then click an empty image position. The new manual point immediately counts. Press **V** or **Select (V)** to return to selection. |
| Merge records for one cell | Command-select at least two objects, then press **M** or click **Merge selected (M)**. The selection cannot contain Neurons. If every parent was accepted, the merged record counts; if any parent was under review, select the merged record and use **Add to count** when appropriate. |
| Delete an incorrect record | Select it, then use **Delete selected**, **Delete**, or **Backspace**. The object is hidden and removed from the count; deletion does not relabel it as Neurons. |
| Reverse an edit | Use **Undo** or **Redo**. The editor retains up to 100 edits in this history. |

For a manual point tied to a particular Z plane, add it while viewing that plane. A point added on MIP has no assigned Z and does not automatically appear in individual-plane views. Clicking an existing marker in Add mode activates that existing object instead of creating a second point there.

## Confirm and reopen

The editor saves a draft as you edit. To create the result files, click **Confirm & save Astrocyte count**. You can leave objects in High Likelihood or Unrecognized; only accepted, non-deleted objects enter the confirmed count. After a successful save, the editor closes and the input area is ready for a new image. If saving fails, the current review session remains open. Further edits to a reopened result remain a draft until you confirm again.

### Resume a review

In **Jobs & Results**, expand the task. Choose **Reopen count** for a confirmed result or **Continue count review** for an unfinished review. The editor restores the saved state and loads a draft if one exists. Confirm the current review before switching to another counting task. To view the files for a completed task, click **Open results folder**.

Keep the task data and session images together. The session JSON alone cannot restore an editable count. If the original TIFF is unavailable, you can still review the saved MIP and edit the count while the session images are intact. You need the original TIFF to rerun the analysis and both the TIFF and the installed counting runtime to view the original Z planes. If you move the TIFF, use **Locate original image…** in the editor. Project Leap checks the file before using it.

### Free up storage after review

Once you have confirmed a count and closed the editor, open **Job details** and click **Delete session images** to see how much space you could free. Choose **Cancel** if you may need to review the count again.

**Delete permanently** removes the review projections, composite preview, and 3D segmentation labels shared by all revisions of this task. You can no longer reopen any revision for review or inspect the original segmentation masks, even if you keep the source TIFF. Project Leap asks for confirmation every time.

The original TIFF, confirmed counts, CSV tables, numbered overlays, and session records remain available.

## Result files

Each confirmation creates a new revision under the task's counting directory:

```text
counting/results/
  revision-001/
    Cell_Count_Overlay.png
    Cell_Counts.csv
    Cell_Count_Session.json
  latest.json
```

| File | Contents |
|---|---|
| `Cell_Count_Overlay.png` | Full-resolution MIP with the current display-channel composition and the accepted cells numbered. It is not a screenshot of the current Z plane. |
| `Cell_Counts.csv` | One row per accepted, non-deleted cell. A zero-cell result contains only the column header. |
| `Cell_Count_Session.json` | The objects, review states, deletion and merge records, display choices, source references, and observation evidence for this revision. Reopening requires the associated task data and session images. |
| `latest.json` | Reference to the most recently confirmed revision. |

The task’s `counting` directory also contains the analysis records, observations, and diagnostics. The nuclear and body label arrays remain available until you delete the session images. See [Methods](methods.en.md) for how these files relate to the count.

### CSV columns

| Columns | Meaning |
|---|---|
| `run_id`, `revision` | Task identity and confirmed revision number. |
| `count` | Total accepted cells in this revision, repeated in each row; do not sum this column. |
| `display_no` | Consecutive number shared by the editor and PNG for this count. It is regenerated from representative Y/X ordering and is not a permanent identity. |
| `id`, `cell_id` | Stable cell-record identity; a manual merge creates a new identity. |
| `x`, `y`, `z` | Representative original-image coordinates. X/Y are in pixels; Z is a zero-based plane index. Blank Z can occur for MIP-added points or merges with different parent Z values. |
| `source` | `auto`: nuclear route; `support_body`: independent body; `dapi_support`: associated nucleus and body; `manual`: manually added point; `merged`: manual merge. |
| `status` | Saved annotation state; rows in this export are `accepted`. |
| `label_artifact_id`, `label_id` | Representative mask's artifact and local label. Interpret them together; manual records may have neither. |
| `plane_anchors`, `plane_anchor_sources` | Recorded per-Z positions and the observation or manual point that supplied each position. |
| `source_observations` | Nuclear/body observations, their mask references, original bounds, and measured evidence. |
| `support`, `association` | Nuclear support measurements and nucleus–body association records, where present. |
| `parent_ids`, `lineage`, `reference_z`, `anchor_parent_id` | Merge provenance: immediate parents, ancestry IDs, retained parent Z references, and the parent supplying the representative XY anchor. |
| `label_ids` | Legacy merged-label references; cells containing several observations retain mask identities in `source_observations`. |
| `point_metadata` | Complete saved point record as JSON. |

Structured columns contain JSON within the CSV cell. For example, UI **Z plane 6** corresponds to source index `5`; a cell with anchors on planes `5`, `6`, and `7` still occupies one CSV row and contributes one to `count`.
