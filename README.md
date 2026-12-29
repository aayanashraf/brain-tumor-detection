# Automated Brain Tumor Detection

MRI scans se brain tumor ko classify karne ka deep learning project. Model ResNet50 (transfer learning) par based hai aur 4 classes predict karta hai: **glioma, meningioma, pituitary, notumor**.

> Yeh project research aur educational purpose ke liye hai. Clinical diagnosis ke liye istemal na karein.

## Project Structure

```
brain_tumor_detection/
├── data/                  # Dataset yahan rakhein
├── models/                # Trained model save hota hai
├── src/
│   ├── config.py          # Paths aur hyperparameters
│   ├── dataset.py         # Data loading aur augmentation
│   ├── model.py           # ResNet50 transfer learning model
│   ├── train.py           # Training loop
│   ├── evaluate.py        # Test set evaluation aur confusion matrix
│   └── predict.py         # Single image prediction
├── app/
│   └── app.py             # Streamlit web app
├── requirements.txt
└── README.md
```

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Dataset

Kaggle se **Brain Tumor MRI Dataset** download karein:
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Zip extract karke `data/` folder mein rakhein. Structure aisa hona chahiye:

```
data/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

## 3. Training

Project root se:

```bash
python -m src.train
```

Best model `models/best_model.pth` mein save hoga.

## 4. Evaluation

```bash
python -m src.evaluate
```

Classification report terminal mein aayega aur confusion matrix `confusion_matrix.png` mein save hoga.

## 5. Streamlit App

```bash
streamlit run app/app.py
```

Browser mein MRI image upload karke prediction aur class-wise probabilities dekh sakte hain.

## Notes

- GPU available ho to training bohat tez hogi. Warna CPU par bhi chal jayegi, lekin time zyada lagega.
- Hyperparameters `src/config.py` mein badal sakte hain.
- Agar Windows par `NUM_WORKERS` ke saath error aaye, to `config.py` mein `NUM_WORKERS = 0` kar dein.
