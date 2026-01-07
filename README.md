
---

## ⚙️ Technologies Used
- Python
- Pandas
- Scikit-learn
- TensorFlow / Keras
- Matplotlib
- Seaborn

---

## 🧠 Model Architecture
- Input Layer: 11 numerical features
- Hidden Layer 1: Dense (64 units, ReLU)
- Hidden Layer 2: Dense (32 units, ReLU)
- Output Layer: Dense (1 unit, Sigmoid)

---

## 🔧 Data Preprocessing
- Converted multiclass quality score into binary target
- Feature scaling using **StandardScaler**
- Stratified train-test split to handle class imbalance

---

## 📊 Model Evaluation
The model is evaluated using:
- Accuracy
- Classification Report (Precision, Recall, F1-score)
- Confusion Matrix
- Training & Validation Learning Curves

---

## ▶️ How to Run the Project (Local)

### 1️⃣ Install Dependencies
```bash
pip install -r requirements.txt