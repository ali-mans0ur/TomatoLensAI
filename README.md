# TomatoLens AI

On-device tomato leaf disease classification: a fine-tuned **YOLOv8n-cls** model that recognizes **11 tomato-leaf health and disease classes**, deployed in a **Flutter Android app** that classifies a photo from the camera or gallery entirely on-device with a LiteRT/TFLite model.

## Results

Evaluated on a fully held-out, class-stratified test set:

| Metric | Value |
|---|---|
| Top-1 accuracy | **97.23%** |
| Top-5 accuracy | **99.85%** |
| Balanced accuracy | **97.32%** |
| Test images | 1,336 |
| Classes | 11 |

![Confusion matrix](docs/images/confusion-matrix.png)

## Dataset

[Tomato Disease — Multiple Sources](https://www.kaggle.com/datasets/cookiefinder/tomato-disease-multiple-sources) (Kaggle), split as:

| Split | Images |
|---|---|
| Train | 25,851 |
| Validation | 5,348 |
| Test (held out, stratified) | 1,336 |

Classes: Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites (two-spotted), Target spot, Tomato yellow leaf curl virus, Tomato mosaic virus, Powdery mildew, and Healthy.

![Class distribution](docs/images/class-distribution.png)

## Approach

- Fine-tuned a pretrained YOLOv8n classification model (224x224 input) instead of training from scratch.
- The dataset's validation folder was split 80/20, stratified by class, to create an independent test set that was never used for training or model selection.
- Evaluated with top-1/top-5 accuracy, balanced accuracy, a confusion matrix, and per-class metrics.
- Exported the trained checkpoint to LiteRT/TFLite for on-device mobile inference.

![Training loss](docs/images/training-loss.png)

## Repository Structure

```
ml/     Training and evaluation notebook + Python requirements
app/    Flutter Android app (camera/gallery, on-device inference)
docs/   Result plots used in this README
```

## Run the Notebook

```bash
cd ml
pip install -r requirements.txt
jupyter notebook tomato_leaf_disease_yolov8_enhanced.ipynb
```

The notebook downloads the dataset from Kaggle, prepares the splits, trains the model, evaluates it on the held-out test set, and exports the mobile model.

## Run the App

See [app/README.md](app/README.md) for build instructions. The trained model is already bundled at `app/assets/models/tomato_leaf_disease.tflite`, so in short: `cd app`, `flutter pub get`, then `flutter run`.

The app shows the top prediction with its confidence plus up to four alternative class scores. It is a whole-image classifier, so it reports one class for the photo and does not draw bounding boxes.

## Tech Stack

Python · PyTorch · Ultralytics YOLOv8 · scikit-learn · Flutter · Dart · LiteRT/TFLite

## Disclaimer

TomatoLens AI is a screening aid, not a professional plant-health diagnosis. Model confidence is not a guarantee of correctness — confirm treatment decisions with a qualified local agricultural specialist.

## Author

Ali Mansour — Computer Engineering student, AI/ML developer.
[LinkedIn](https://www.linkedin.com/in/ali-mansour-6114b1315/) · [GitHub](https://github.com/ali-mans0ur)
