# Face Detection System

![Python](https://img.shields.io/badge/Python-3.x-yellow)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-brightgreen)
![Status](https://img.shields.io/badge/Documentation-Updated-blue)

Face Detection System is a modular face detection project developed with Python and OpenCV. The project compares two different approaches for face detection on images, videos, and real-time webcam streams:

- Haar Cascade
- DNN (SSD + ResNet-10)

The repository includes both a desktop GUI and a CLI workflow, together with performance profiling, result export, benchmark reporting, and test files.

---

## 1. Project Overview

### 1.1 Objective
The main objective of this project is to detect human faces from different visual sources and compare classical and deep learning based approaches in terms of speed and practical detection capability.

### 1.2 Supported workflows
- Single image face detection
- Video file face detection
- Real-time webcam face detection
- Algorithm comparison mode
- Performance report generation
- CLI benchmark mode

### 1.3 Implemented algorithms

| Algorithm | Type | Strength | Limitation |
| --- | --- | --- | --- |
| Haar Cascade | Classical computer vision | Fast and lightweight | Sensitive to pose and illumination |
| DNN (SSD + ResNet-10) | Deep learning based | More robust detections | Slower on CPU |

---

## 2. Repository Structure

```text
face_detection_system/
├── core/
│   ├── detector_base.py
│   ├── dnn_detector.py
│   ├── haar_detector.py
│   ├── performance_profiler.py
│   └── result_model.py
├── gui/
│   ├── app.py
│   ├── panels/
│   │   ├── canvas_panel.py
│   │   ├── control_panel.py
│   │   └── metrics_panel.py
│   └── widgets/
│       ├── algorithm_selector.py
│       └── threshold_slider.py
├── dataset/
│   ├── sample_faces/
│   │   ├── images/
│   │   ├── labels/
│   │   │   └── annotations.json
│   │   └── README.md
│   └── sample_faces_augmented/
│       ├── images/
│       ├── labels/
│       │   └── annotations.json
│       └── README.md
├── models/
│   └── deploy.prototxt
├── results/
│   ├── summary.txt
│   ├── sample_dataset_eval/
│   │   ├── comparison.png
│   │   ├── evaluation_summary.json
│   │   ├── evaluation_summary.md
│   │   ├── fps_series.png
│   │   ├── raw_metrics.csv
│   │   └── summary.txt
│   └── sample_dataset_eval_augmented/
│       ├── comparison.png
│       ├── evaluation_summary.json
│       ├── evaluation_summary.md
│       ├── fps_series.png
│       ├── raw_metrics.csv
│       └── summary.txt
├── tests/
│   ├── test_dnn_detector.py
│   ├── test_haar_detector.py
│   └── test_profiler.py
├── utils/
│   ├── export_utils.py
│   ├── image_utils.py
│   └── video_capture.py
├── docs/
│   ├── benchmark_table.md
│   └── figures/
│       ├── comparison-placeholder.svg
│       ├── input-placeholder.svg
│       ├── output-dnn-placeholder.svg
│       └── output-haar-placeholder.svg
├── sample_inputs/
│   ├── README.md
│   ├── portrait_01.jpg
│   ├── portrait_02.jpg
│   └── portrait_03.jpg
├── sample_outputs/
│   ├── README.md
│   ├── dnn-portrait_01.jpg
│   ├── dnn-portrait_02.jpg
│   ├── dnn-portrait_03.jpg
│   ├── haar-portrait_01.jpg
│   ├── haar-portrait_02.jpg
│   └── haar-portrait_03.jpg
├── PROJE_RAPORU.md
├── README.md
├── main.py
└── requirements.txt
```

---

## 3. Technologies and Libraries

The project currently uses the following technologies:

- Python 3
- OpenCV
- NumPy
- Matplotlib
- Pillow
- Tkinter
- Pytest

### Key implementation components
- `core/haar_detector.py`: Haar Cascade detector
- `core/dnn_detector.py`: OpenCV DNN based detector
- `core/performance_profiler.py`: performance metrics and visualization
- `gui/app.py`: desktop application
- `main.py`: CLI and GUI entry point
- `utils/export_utils.py`: report export helpers

---

## 4. Installation

### 4.1 Requirements
- Python 3.8 or newer
- A system capable of running OpenCV

### 4.2 Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 4.3 DNN model note
The DNN model is configured to download automatically on first use if the `.caffemodel` file is not available locally.

---

## 5. Usage

### 5.1 GUI mode

```bash
python3 main.py
```

### 5.2 CLI mode

#### Image mode
```bash
python3 main.py --cli --mode image --source example.jpg --algo both
```

#### Video mode
```bash
python3 main.py --cli --mode video --source example.mp4 --algo dnn
```

#### Benchmark mode
```bash
python3 main.py --cli --mode benchmark --source images/ --algo both
```

#### Benchmark mode with labeled evaluation
```bash
python3 main.py --cli --mode benchmark \
  --source dataset/sample_faces_augmented/images \
  --gt dataset/sample_faces_augmented/labels/annotations.json \
  --algo both \
  --output results/sample_dataset_eval_augmented
```

### 5.3 CLI parameters

| Parameter | Description |
| --- | --- |
| `--algo` | `haar`, `dnn`, `both` |
| `--output` | output directory |
| `--max_frames` | maximum number of frames in video mode |
| `--dnn_conf` | DNN confidence threshold |
| `--haar_scale` | Haar scale factor |
| `--haar_neigh` | Haar minimum neighbors |
| `--gt` | ground-truth annotation JSON for labeled evaluation |
| `--iou_thr` | IoU threshold for precision / recall / F1 matching |

---

## 6. Current Benchmark Summary

The repository already contains a performance summary in `results/summary.txt`. Based on that output, the current benchmark values are:

| Metric | Haar Cascade | DNN (SSD + ResNet) |
| --- | ---: | ---: |
| Frame count | 715 | 714 |
| Average inference time (ms) | 9.9108 | 28.6583 |
| Minimum time (ms) | 1.8402 | 20.7550 |
| Maximum time (ms) | 33.1229 | 62.2385 |
| Standard deviation (ms) | 6.5447 | 8.6124 |
| Average FPS | 100.9005 | 34.8939 |
| Average detections per frame | 0.6965 | 0.8852 |

### Interpretation
- Haar Cascade is approximately **2.89x faster** than DNN in the recorded benchmark.
- DNN reports approximately **27.09% more detections per frame** than Haar in the recorded experiment.
- This supports the expected trade-off: Haar is more suitable for speed-oriented scenarios, while DNN is more suitable for robust detection quality.

For a more presentation-friendly version, see:
- `docs/benchmark_table.md`

---

## 7. Documentation

### Main documents
- `PROJE_RAPORU.md`: academic style project report in Turkish
- `docs/benchmark_table.md`: benchmark-focused summary table
- `dataset/sample_faces/README.md`: base sample dataset definition and labeling notes
- `dataset/sample_faces_augmented/README.md`: 51-image augmented labeled dataset definition
- `sample_inputs/README.md`: sample input asset guide
- `sample_outputs/README.md`: sample output asset guide

### Recommended usage in a final submission
If the project will be submitted as a course or thesis-style project, the following order is recommended:
1. Use `README.md` for repository navigation and setup.
2. Use `PROJE_RAPORU.md` as the main project report.
3. Use the included `dataset/sample_faces_augmented/` set for a reproducible labeled evaluation.
4. Replace placeholder images in `docs/figures/` with your own screenshots if needed.
5. Extend `sample_inputs/` and `sample_outputs/` with more scenarios.

---

## 8. Labeled Evaluation Dataset

The repository now includes two related labeled datasets:

- `dataset/sample_faces/`: 3 real base portrait images with manual face annotations
- `dataset/sample_faces_augmented/`: 51 labeled images generated from the base set using controlled augmentations

The augmented set is the recommended evaluation dataset for reporting because it provides a larger and more stable benchmark than the original 3-image base set.

### Labeled evaluation results

The benchmark on the 51-image labeled augmented dataset produced the following results:

| Algorithm | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: |
| Haar Cascade | 0.2846 | 0.6863 | 0.4023 |
| DNN (SSD + ResNet) | 1.0000 | 1.0000 | 1.0000 |

### Output files produced by evaluation

- `results/sample_dataset_eval_augmented/summary.txt`
- `results/sample_dataset_eval_augmented/evaluation_summary.md`
- `results/sample_dataset_eval_augmented/evaluation_summary.json`
- `results/sample_dataset_eval_augmented/comparison.png`
- `results/sample_dataset_eval_augmented/fps_series.png`
- `results/sample_dataset_eval_augmented/raw_metrics.csv`

---

## 9. Real Example Inputs and Outputs

### Sample input images

Real sample inputs are included in:

- `sample_inputs/portrait_01.jpg`
- `sample_inputs/portrait_02.jpg`
- `sample_inputs/portrait_03.jpg`

### Sample output images

Annotated outputs are included in:

- `sample_outputs/haar-portrait_01.jpg`
- `sample_outputs/haar-portrait_02.jpg`
- `sample_outputs/haar-portrait_03.jpg`
- `sample_outputs/dnn-portrait_01.jpg`
- `sample_outputs/dnn-portrait_02.jpg`
- `sample_outputs/dnn-portrait_03.jpg`

These output files were generated directly from the current implementation.

---

## 10. Visual Placeholders

The repository now contains visual placeholders that can be replaced with real project screenshots.

### Input example placeholder
![Input Placeholder](docs/figures/input-placeholder.svg)

### Haar output placeholder
![Haar Placeholder](docs/figures/output-haar-placeholder.svg)

### DNN output placeholder
![DNN Placeholder](docs/figures/output-dnn-placeholder.svg)

### Comparison placeholder
![Comparison Placeholder](docs/figures/comparison-placeholder.svg)

These images are intentionally placeholders so the report and README can keep a thesis/report format even before real outputs are added.

---

## 11. GUI Behavior Update

After the latest update, the GUI now exports and opens the comparison chart automatically after image analysis and when video/webcam processing finishes.

Generated GUI outputs:
- `results/comparison.png`
- `results/fps_series.png`
- `results/summary.txt`
- `results/raw_metrics.csv`

This means the comparison graph is now visible on screen immediately after analysis, instead of requiring a separate manual step.

---

## 12. What Can Be Added Next

The following improvements would strengthen the project academically and technically:

### Academic/reporting improvements
- Add a fixed dataset definition and source information
- Add labeled test data and compute precision / recall / F1
- Add real benchmark screenshots and result figures
- Add a comparison table for different thresholds

### Technical improvements
- Add more detectors such as MTCNN, RetinaFace, or YOLO-based models
- Add processed video export
- Add GPU benchmark results
- Add Docker-based reproducible setup

---

## 13. Repository Link

GitHub repository:

- https://github.com/reycodeart/face_detection_system
