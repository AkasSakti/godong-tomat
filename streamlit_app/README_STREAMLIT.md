# Streamlit Deployment Guide (EfficientNetB0)

## 1) Place model file
Put trained model here:

`models/tomato_model.keras`

## 2) Install dependencies
```bash
pip install streamlit tensorflow pillow numpy
```

## 3) Run app
```bash
streamlit run streamlit_app/app.py
```

## 4) Use endpoint
- Upload tomato leaf image (`.jpg`, `.jpeg`, `.png`)
- App returns top class and confidence
- Probability bars shown for all six classes

## Model class order
1. Tomato_Early_blight
2. Tomato_Healthy
3. Tomato_leaf_late_blight
4. Tomato_leaf_yellow_curl_virus
5. Tomato_mold_leaf
6. Tomato_septora_leaf_spot

## Important note
This endpoint assumes the loaded `.keras` model expects input shape `(224, 224, 3)` and can consume raw image pixel scale as in the original EfficientNet notebook pipeline.
