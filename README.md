# Small-object detection in drone images (VisDrone)

Fine-tuning YOLOv8 on the VisDrone aerial dataset, and measuring how much higher input resolution and sliced inference (SAHI) help with tiny objects, using COCO AP_small.

<!-- TODO after the runs: assets/demo.gif -->

## Motivation

From a drone at 50 to 100 m, people and cars cover only a few pixels. On the VisDrone2019-DET **val** split (548 images, 38,759 labelled objects), we measured:

- **68.6 %** of objects are *small* by the COCO definition (area < 32×32 px), 28.7 % medium and 2.8 % large.
- The median object is about **23 px** across (√(w·h)). Most val images are 1360×765 (408 of 548); the rest are 960×540 (121) or 1920×1080 (19).

![box size histogram](results/box_size_hist_val.png)

A detector run at 640 px first shrinks a 1360 px wide image 2.1× (a 1920 px image 3×), so a 15 px pedestrian becomes about 7 px (5 px). Each cell of YOLOv8's finest output grid covers 8×8 input pixels, so such an object falls inside a single cell.

## Method

1. **Data.** VisDrone2019-DET train (6,471 images) and val (548 images), converted to YOLO format by [`src/prepare_data.py`](src/prepare_data.py). Ignored regions (category 0) and "others" (category 11) are not training targets.
2. **Fine-tuning.** COCO-pretrained YOLOv8s, fine-tuned for 50 epochs at 640 px (baseline) and at 1024 px ([`src/train.py`](src/train.py)).
3. **Evaluation.** [`src/evaluate.py`](src/evaluate.py) converts the original annotations and the predictions to COCO JSON and runs pycocotools:
   - AP, AP50, AP_small, AP_medium, AP_large, with **up to 500 detections per image per class** (crowded images have more than 100 objects);
   - ignored regions and "others" are added as COCO *crowd* boxes, so detections there count as neither a hit nor a false positive;
   - checked with [`tests/test_evaluate.py`](tests/test_evaluate.py): ground truth scored as predictions gives AP = 1.0, boxes on ignored regions leave it at 1.0, and removing half of the small objects lowers only AP_small.
4. **Sliced inference (SAHI).** [`src/sahi_infer.py`](src/sahi_infer.py) splits each image into 512 or 640 px tiles with 20 % overlap, detects objects in every tile plus one full-image pass, and merges duplicate boxes with NMS (IoU 0.5). It is evaluated with exactly the same code and confidence threshold (0.01) as full-image inference.

## Results

<!-- TODO: paste results/results_table.md here after the Kaggle runs. Do not type numbers by hand. -->
*Pending: training runs on Kaggle.*

## What worked / what didn't

<!-- TODO: write after looking at the real results -->
*Pending.*

## How to reproduce

```bash
git clone https://github.com/radhe-ace/visdrone-small-object-detection.git
cd visdrone-small-object-detection
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/prepare_data.py --splits train val          # download + convert (~1.5 GB)
python src/dataset_stats.py --split val                 # class counts, size histogram
python tests/test_evaluate.py                           # sanity-check the metric code

python src/train.py --name y8s_640  --imgsz 640  --epochs 50 --batch 16 --device 0
python src/train.py --name y8s_1024 --imgsz 1024 --epochs 50 --batch 8  --device 0

python src/evaluate.py   --model runs/y8s_640/weights/best.pt --imgsz 640 --tag y8s_640_full --device 0
python src/sahi_infer.py --model runs/y8s_640/weights/best.pt --slice 640 --tag y8s_640_sahi640 --device cuda:0
python src/make_table.py                                # -> results/results_table.md
python src/visualize.py compare --full y8s_640_full --sahi y8s_640_sahi640
```

GPU training was done on Kaggle with [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb).

## References

- P. Zhu et al., *Detection and Tracking Meet Drones Challenge*, IEEE TPAMI 2021. VisDrone dataset: https://github.com/VisDrone/VisDrone-Dataset
- G. Jocher, A. Chaurasia, J. Qiu, *Ultralytics YOLOv8*, 2023. https://github.com/ultralytics/ultralytics
- Y. Zhao et al., *DETRs Beat YOLOs on Real-time Object Detection* (RT-DETR), CVPR 2024.
- F. C. Akyon, S. O. Altinuc, A. Temizel, *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection* (SAHI), ICIP 2022.
- T.-Y. Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014.
