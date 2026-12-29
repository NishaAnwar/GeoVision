# GeoVision: AI-Powered Satellite Image Analysis and Land Cover Classification

Classifies satellite images into land-cover types with transfer learning (PyTorch),
preprocesses them with OpenCV, explains predictions with Grad-CAM and serves it all
through Streamlit.

## Run it
1. **Train** (free GPU): open `train_colab.ipynb` in Google Colab and follow it.
   Or locally: `pip install -r requirements.txt` then `python train.py`.
2. Put the downloaded `model.pt` in `checkpoints/`.
3. **Start the app:** `streamlit run app.py`

Compare the two architectures:
`python train.py --arch mobilenet_v2 --out checkpoints/mobilenet.pt`

## Dataset
[EuroSAT](https://github.com/phelber/EuroSAT) RGB: 27,000 labelled Sentinel-2 tiles,
64×64 pixels, 10 classes. `train.py` downloads it through torchvision.
Split per class: 70% train, 15% validation, 15% test (seed 42).

| Project category | EuroSAT classes |
|---|---|
| Residential buildings | Residential |
| Forest | Forest |
| Agricultural land | AnnualCrop, PermanentCrop, Pasture |
| River | River |
| Highway | Highway |
| Industrial areas | Industrial |
| Additional | HerbaceousVegetation, SeaLake |

## Method
- **Preprocessing:** decode, BGR to RGB, resize to 224×224, ImageNet normalisation.
  Training adds flips, 90° rotations and brightness/contrast jitter.
- **Transfer learning:** ImageNet weights; 2 epochs training the new classifier only,
  then 8 epochs fine-tuning the whole network at a lower learning rate (AdamW, cosine schedule).
- **Model selection:** best validation accuracy; the test set is evaluated once.
- **Grad-CAM:** gradients of the predicted class weight the last convolutional feature maps.

## Results
Measured on the held-out test set (4,050 images).

| Model | Test accuracy | Macro F1 |
|---|---|---|
| ResNet18 | 98.42% | 0.983 |
| MobileNetV2 | not trained | not trained |

ResNet18 misclassified 64 of 4,050 test images. PermanentCrop was the hardest class
(recall 94.7%), mostly confused with AnnualCrop and HerbaceousVegetation.
Fine-tuning raised validation accuracy from 92.7% to 98.6%.

## Limitations
- Each image gets one label; this is not pixel-level segmentation.
- Only RGB bands are used.
- Imagery from other sensors, zoom levels or regions may be misclassified, and the
  model always picks one of its 10 classes, even for unrelated pictures.
- The random split can place neighbouring tiles in train and test, which may
  overstate performance on new regions.
- Grad-CAM is coarse (a 7×7 map) and shows influence, not object boundaries.
