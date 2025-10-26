
# Urdu Text Recognition using CNN-based OCR

---

### 📝 Overview

This project implements an **OCR-based Machine Learning pipeline** to recognize **Urdu script** from images. It uses a **Convolutional Neural Network (CNN)** trained on labeled Urdu text images to predict characters accurately. The system improves **multilingual document accessibility** and can be extended for real-world Urdu OCR applications.

---

### 🚀 Key Features

* CNN-based model for **Urdu text recognition**.
* Preprocessing includes resizing, normalization, and grayscale conversion.
* Dataset balancing and **train-test split** for robust evaluation.
* Saves trained **model** (`urdu_ocr_model.h5`) and **label encoder** (`urdu_label_encoder.pkl`).
* Provides a simple **prediction pipeline** for new images.

---

### 📂 Dataset Structure

```
dataset/
│
├── image1.png
├── image2.png
├── ...
├── gt.txt         # Text labels for each image (format: image_name label)
```

**`gt.txt` Example:**

```
img1.png اردو
img2.png تعلیم
img3.png سائنس
```

> Each image corresponds to one Urdu word or character. Ensure images are in `.png`, `.jpg`, or `.jpeg` format.

---

### ⚙️ Installation

Install required dependencies:

```
pip install numpy opencv-python tensorflow scikit-learn
```

---

### 🧩 Project Architecture

| Component               | Description                                                              |
| ----------------------- | ------------------------------------------------------------------------ |
| **load_dataset()**      | Loads images and labels, preprocesses to grayscale and resizes to 64x64. |
| **LabelEncoder**        | Encodes Urdu text labels into integers for model training.               |
| **CNN Model**           | Three-layer convolutional network with batch normalization and dropout.  |
| **train_test_split**    | Splits dataset into training and testing sets (80/20 split).             |
| **ModelCheckpoint**     | Saves the best-performing model during training.                         |
| **Prediction Pipeline** | Loads model and encoder to predict Urdu text on new images.              |

---

### 🧠 Model Setup

* **Input:** 64x64 grayscale images.
* **Architecture:** 3 Conv2D layers → MaxPooling → Flatten → Dense layers → Softmax output.
* **Loss Function:** Categorical Cross-Entropy.
* **Optimizer:** Adam, learning rate 1e-3.
* **Batch Size:** 32
* **Epochs:** 20

---

### 🧮 Training Example

```python
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=32,
    callbacks=[checkpoint]
)
```

**Evaluation:**

```python
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc*100:.2f}%")
```

---

### 🔮 Prediction Example

```python
img = cv2.imread("test_image.png", cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (64, 64))
img = np.expand_dims(img, axis=(0, -1)) / 255.0

pred = model.predict(img)
pred_label = encoder.inverse_transform([np.argmax(pred)])
print("Predicted Urdu Text:", pred_label[0])
```

---

### ☁️ Future Enhancements

* Support **sequence-to-sequence OCR** for full Urdu sentences.
* Integrate with **Tesseract OCR** for hybrid recognition.
* Build a **web application** for live Urdu OCR.
* Implement **data augmentation** for improved accuracy.

---

### 🧑‍💻 Author

**Abrar Ahmad**
* M.Tech in Artificial Intelligence | 
* Email: [abrar.ahmad@iust.ac.in](mailto:abrar.ahmad@iust.ac.in)
* LinkedIn: [linkedin.com/in/siyran-shafi](https://www.linkedin.com/in/siyran-shafi)
* GitHub: [github.com/siyran-shafi](https://github.com/siyran-shafi)

---

### 📜 License

This project is released under the **MIT License**. You are free to use, modify, and distribute it with proper credit to the author.

---

If you want, I can **also generate this as a ready-to-upload `README.md` file** with proper Markdown formatting and example images for GitHub.

Do you want me to do that?
