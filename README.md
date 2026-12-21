# 🍔 Food Recognition with Transfer Learning (Food-101)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

Classifies food photos into **101 dishes** using transfer learning on MobileNetV2. The goal of the task was food recognition plus calorie estimation; the recognition model is built here, and calorie estimation is the next step.

## 📊 Results

* Dataset loaded: **101,000 images, 101 classes**, 80/20 train/validation split.
* Model built and trained on top of a frozen, ImageNet-pretrained MobileNetV2.
* **Calorie estimation is not implemented yet:** Food-101 has no calorie labels. The planned approach is a lookup table
  of average calories per dish, applied to the predicted class.

## ⚙️ How it works

1. `image_dataset_from_directory` loads `images/<class>/*.jpg` at 128×128 with a validation split.
2. Augmentation and MobileNetV2 preprocessing.
3. Model: MobileNetV2 base (frozen) → GlobalAveragePooling → Dense(128, ReLU) → Dense(101, softmax).
4. Trained with Adam and sparse categorical cross-entropy, evaluated on the validation set.

## 📁 Data

Download [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) and extract it so the images are at
`data/food-101/images/<class name>/*.jpg` (the path is set by `dataset_path` in the first cell).

## 🚀 Run it

```bash
pip install tensorflow jupyter
jupyter notebook "Task-5.ipynb"
```

---

Built by **Zeyad Tantawy** as part of the Prodigy InfoTech Machine Learning internship (Task 5) · [LinkedIn](https://www.linkedin.com/in/zeyad-tantawy-6a5859314/) · [GitHub](https://github.com/Zeyad-Tantawy1)
