# Applied Computer Vision with YOLO

**Detection · Multi-object tracking · Video analytics · Custom fine-tuning**

A four-project learning portfolio by Mahmoud Mourad. Built using Python, Ultralytics YOLO26, OpenCV, ByteTrack and Roboflow.

| Project | Focus | Verified status |
| --- | --- | --- |
| [Fire & Smoke Detection](notebooks/01_fire_smoke_detection.ipynb) | Custom detection, data preparation, evaluation, annotated video | Synthetic dataset preparation PASS; actual training pending |
| [Object Tracking & Line-Crossing Analytics](notebooks/02_object_tracking_counting.ipynb) | Tracking IDs, virtual line, IN/OUT counts | CPU smoke test PASS: 62/62 processed & decoded frames; model reported 2 IN, 1 OUT |
| [VisionEye Spatial Object Mapping](notebooks/03_visioneye_spatial_mapping.ipynb) | Tracking and visual links from observation point | CPU smoke test PASS: 62/62 frames, detections in all 62, up to 23 tracks per frame |
| [Underwater Object Detection](notebooks/04_underwater_object_detection.ipynb) | Neural Ocean dataset and training pipeline | Synthetic dataset preparation PASS after label-path fix; actual training pending |

## Reproduce

1. Create a Python 3.12 virtual environment. Install an appropriate CPU or CUDA build of PyTorch and torchvision from [PyTorch](https://pytorch.org/get-started/locally/).
2. Run `python -m pip install -r requirements.txt`.
3. Run each notebook from its own working directory. For video projects, put your authorized video in `videos/traffic_video.mp4` or `videos/visioneye_video.mp4`, respectively. Adjust counting line or observation point for the scene.
4. For the two custom-model notebooks, provide your own Roboflow API key through the notebook's secure prompt or supported secret mechanism. Do not commit credentials. Dataset downloads require applicable access.
5. For training, first look for prior `last.pt` / `results.csv` files before starting a new run. Prefer an available CUDA GPU, nano model, small batch (2–4), and a short initial validation run. The notebook training targets remain 50 and 60 epochs; resource constraints or early stopping may alter completed epochs. Record actual results.

## Verification

The two inference notebooks were executed cell by cell, with no code modifications, using Python 3.12, torch 2.16.0+cpu, torchvision 0.29.2+cpu, ultralytics 8.4.271, OpenCV 5.1.0, pretrained `yolo26n.pt`, and the [Ultralytics sample clip](https://github.com/ultralytics/assets/releases/download/v0.0.0/solutions_ci_demo.mp4) (640 × 360, 30 FPS, 62 frames, audio removed). Output video frame count was decoded and checked against the input. See [counting evidence](verification/object_counting.json) and [mapping evidence](verification/visioneye.json). Counts are model outputs, not manually validated accuracy. Neither experiment is a real-time throughput benchmark. The verification runner executes notebook code in order and checks output frames; use it only for the two inference notebooks.

The Fire & Smoke dataset uses Roboflow `gfo-fc1de/fire-and-smoke-detector-yykya`, v14. Neural Ocean uses `neural-ocean/neural_ocean`, v3. Both dataset path preparation steps were tested against small synthetic fixtures, not against the actual datasets. The Neural Ocean label summary now resolves labels beside each images directory rather than from the dataset root (synthetic case: 0/0/0 before, 1/1/1 after).

No custom trained weights, real dataset metrics, or external test results are claimed. Large datasets, model checkpoints and sample footage are excluded. Refer to the upstream dataset/model/video terms before redistributing any assets. Notebook outputs are cleared, and original source copies were retained separately.
