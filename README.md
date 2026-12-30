# CellVision AI

**Blood cell detection, instance segmentation and counting** · Radhika Gupta

CellVision AI uses a fine-tuned YOLOv8s-seg model to locate red blood cells (RBCs), white blood cells (WBCs) and platelets in blood smear images. The Streamlit dashboard displays each predicted object as a box and a mask, then counts the detections by class.

On 17 test images, tuning the confidence and suppression thresholds reduced mean absolute error in the total count from **3.71 to 1.47 cells per image**. Platelet counting became slightly less accurate.

![Dashboard comparing a smear with predicted boxes and masks for 33 RBCs, one WBC and one platelet](screenshots/dashboard.webp)

*Example prediction from one test image. Counts refer to the visible field only. This research demo cannot estimate blood concentrations or provide a clinical diagnosis.*

## Run the dashboard locally

Use Python 3.10 in a virtual environment. From the repository root, run the following commands.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true
```

Open [the local dashboard](http://127.0.0.1:8502) and keep the terminal open. Upload a de-identified JPG or PNG. The app uses the checkpoint at [best.pt](models/BloodCell_YOLOv8s_seg/weights/best.pt) and runs on CUDA when available, with CPU fallback. No Roboflow key is needed for inference.

Select **Optimized** for the validation-selected counting settings, **Baseline** to compare predictions or **Custom** to adjust both thresholds. Download the counts and individual detections as CSV files, or save the annotated images as PNG files. For the optional sample picker, place test images in `datasets/BloodCells/test/images/`.

<details>
<summary>View the distribution chart, detection scores and export controls</summary>

![Class distribution and detection coordinates with CSV and PNG export options](screenshots/exports.webp)

</details>

## How it works

```mermaid
flowchart TD
    A[Blood smear image] --> B[YOLOv8s-seg]
    B --> C[Confidence filtering and NMS]
    C --> D[Boxes and class scores]
    C --> E[Instance masks]
    D --> F[Counts by class]
    E --> G[Streamlit dashboard]
    F --> G
    G --> H[CSV and PNG exports]
```

The model predicts boxes and masks in a single pass. Non-maximum suppression (NMS) filters overlapping predictions. Each retained detection contributes one count to its predicted class.

## Test results

### Detection and segmentation

The original evaluation used 562 labeled instances across 17 images. The table reports percentage scores from that evaluation, before the separate counting threshold experiment.

| Task | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: |
| Detection | 96.17% | 92.59% | 96.26% | 79.00% |
| Instance segmentation | 94.49% | 91.02% | 94.27% | 68.09% |

[View sample predictions](results/model_predictions.png) · [View dataset annotations](results/annotation_visualization.png)

### Counting

I evaluated [48 threshold combinations](results/threshold_optimization.csv) on 18 validation images, selecting the lowest total-count MAE with RMSE as the tie-breaker. The confidence threshold increased from 0.25 to **0.50** and the NMS IoU threshold decreased from 0.70 to **0.40**. The model weights stayed fixed.

| Class | Labeled | Baseline | Optimized | Baseline MAE | Optimized MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| RBC | 526 | 586 | 532 | 3.6471 | 1.2941 |
| WBC | 17 | 18 | 17 | 0.0588 | 0.0000 |
| Platelets | 19 | 19 | 18 | 0.2353 | 0.2941 |
| **Total** | **562** | **623** | **567** | **3.7059** | **1.4706** |

Total-count MAE fell **60.32%** and RMSE fell from **4.3858 to 1.7987** cells per image. Errors were smaller on 13 images, unchanged on two and larger on two. Each image's total is evaluated separately because overcounts and undercounts can cancel across images and classes.

![Baseline and optimized counting errors and predictions across 17 test images](results/performance_comparison.png)

[Full comparison](results/baseline_vs_optimized.csv) · [Baseline predictions](results/cell_count_comparison.csv) · [Optimized predictions](results/optimized_predictions.csv)

## Data and training

- **Dataset** — [blood cells, version 2](https://universe.roboflow.com/bos-workspace-cpyey/blood-cells-e2bll) by Bos Workspace on Roboflow Universe, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dashboard samples and figures include model overlays on dataset images.
- **Export** — 423 training, 18 validation and 17 test images. These 458 exported files include augmented examples. The raw dataset is excluded from this repository.
- **Training** — Fine-tuned pretrained YOLOv8s-seg weights at image size 640 with AdamW, initial learning rate 0.001 and batch size 16. Early stopping ended training at epoch 43 and selected epoch 33.
- **Environment** — Python 3.10, PyTorch 2.11.0 with CUDA 12.8, Ultralytics 8.4.266, Streamlit 1.65.0 and Plotly 7.3.0. The [dependency list](requirements.txt) is unpinned, so installations can vary.

The [Jupyter notebook](notebooks/Blood_Cell_Detection_Segmentation.ipynb) documents the experiments. For training, download the YOLOv8 instance segmentation export, check local paths and use a GPU for the CUDA training cells. Supply any required private API key only through a secure prompt.

## Limitations

The test split has just 17 WBCs and 19 platelets. Each image contains one labeled WBC, so matching all WBC counts gives limited evidence for more varied samples. The threshold study followed an initial inspection of test results. Independent evaluation on new slides and imaging systems is still needed.
