# NEU Steel Surface Defect Detection
A Deep Learning project that classifies steel surface images into six defect categories using a Convolutional Neural Network (CNN), trained on the NEU-DET dataset.
## 🚀 Live Demo
**[Open Live Streamlit App](https://neu-steel-defect-detection-by-harsh-kapoor.streamlit.app/)**
## 📌 Project Overview
This project uses computer vision and deep learning to identify defects in steel surfaces through an interactive Streamlit application.
### Dataset
- Dataset: NEU-DET
- Total Images: 1,800
- Defect Classes: 6
- Images per Class: 300
- Image Format: Grayscale
- Input Size: 64 × 64 pixels
### Defect Categories
1. Crazing
2. Inclusion
3. Patches
4. Pitted Surface
5. Rolled-in Scale
6. Scratches
## 📒 Project Notebooks
| Notebook | Description |
|---|---|
| [01 - Data Ingestion & Cleaning](01_Data_Ingestion_Cleaning_Annotated.ipynb) | Image scanning, validation and preprocessing |
| [02 - Exploratory Data Analysis](02_NEU_EDA_Annotated.ipynb) | Class distribution and image analysis |
| [03 - CNN Model Building](03_CNN_Model_Building_Annotated.ipynb) | CNN architecture, training and evaluation |
| [04 - Prediction & Evaluation](04_Prediction_Annotated.ipynb) | Predictions, confusion matrix and classification report |
## 📊 Model Performance
- Model: CNN (3 Convolutional Blocks)
- Input Shape: 64 × 64 × 1
- Test Accuracy: **89.7%**
- Test Loss: **0.230**
### Class-wise F1 Scores
| Defect Class | F1 Score |
|---|---:|
| Inclusion | 0.796 |
| Pitted Surface | 0.766 |
| Rolled-in Scale | 0.960 |
| Patches | 0.959 |
## 🖥️ Streamlit Application
- Home: Project overview
- EDA: Dataset visualizations
- Conclusion: Model performance
- Prediction: Upload an image and predict its defect category
## 🛠️ Technologies Used
Python, TensorFlow, Keras, NumPy, Pandas, Matplotlib, Pillow, Streamlit, SQLite, Jupyter Notebook, Git and GitHub.
## ⚙️ Run Locally
```bash
git clone https://github.com/harshkapoor-developer/NEU-Steel-Surface-Defect-Detection.git
cd NEU-Steel-Surface-Defect-Detection/streamlit_app
pip install -r requirements.txt
streamlit run Home.py
## 👨‍💻 Author
**Harsh Kapoor**
- GitHub: https://github.com/harshkapoor-developer
- LinkedIn: https://linkedin.com/in/harsh-kapoor11
**Live Demo:** https://neu-steel-defect-detection-by-harsh-kapoor.streamlit.app/
