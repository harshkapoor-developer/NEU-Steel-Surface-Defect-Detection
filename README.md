# NEU Steel Surface Defect Detection Project

Classifies steel-surface images into one of six defect types using a CNN, trained on the
NEU-DET dataset (1800 grayscale images, 6 classes, 300 images/class).

## Project flow (run in this order)
1. `01_Data_Ingestion_Cleaning_Annotated.ipynb`: scan image folders, build metadata table,
   check for corrupt/duplicate files, re-split into train/val/test, resize + normalize,
   save `.npz` + `neu_clean_data.csv` + `neu.db`.
2. `02_NEU_EDA_Annotated.ipynb`: class balance, sample images per class, pixel intensity distribution.
3. `03_CNN_Model_Building_Annotated.ipynb`: build and train the CNN, plot accuracy/loss curves,
   evaluate on the test set, save the model + metadata.
4. `04_Prediction_Annotated.ipynb`: single-image and batch predictions, confusion matrix,
   classification report.

## App
    cd streamlit_app
    pip install -r requirements.txt
    streamlit run Home.py

## Result
CNN (3 conv blocks, 64x64 grayscale input): **test accuracy 89.7%**, test loss 0.230.

Hardest classes: `inclusion` (F1 0.796) and `pitted_surface` (F1 0.766) — visually similar
surface textures. Easiest: `rolled-in_scale` (F1 0.960), `patches` (F1 0.959).

## Notes
- Original dataset (`archive.zip` / NEU-DET) has `train` (240 imgs/class) and `validation`
  (60 imgs/class) folders with Pascal-VOC XML annotations (unused here — only classification
  labels are used, not bounding boxes).
- The original `train` folder was re-split 85/15 into train/val; the original `validation`
  folder is used as a fully held-out **test** set.
- Images are converted to grayscale and resized to 64x64 before training, to keep training fast
  on CPU while still reaching ~90% test accuracy.
- `tensorflow-cpu` is used; the saved model is a standard Keras `.keras` file.
