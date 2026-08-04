import os
import pickle
import numpy as np
import streamlit as st
from PIL import Image, ImageStat

st.set_page_config(page_title='Tomato Leaf Disease Classifier', page_icon=':tomato:', layout='centered')

DEFAULT_MODEL_PATH = os.path.join('models', 'tomato_leaf_model.pkl')
IMAGE_SIZE = (32, 32)
HIST_BINS = 16


@st.cache_resource
def load_model(model_path: str):
    if not os.path.exists(model_path):
        return None
    with open(model_path, 'rb') as file:
        return pickle.load(file)


def extract_features(image: Image.Image) -> np.ndarray:
    rgb = image.convert('RGB')
    small = rgb.resize(IMAGE_SIZE)
    pixels = np.asarray(small, dtype=np.float32).reshape(-1) / 255.0

    rgb_arr = np.asarray(rgb.resize((64, 64)), dtype=np.uint8)
    hsv_arr = np.asarray(rgb.convert('HSV').resize((64, 64)), dtype=np.uint8)

    hist_features = []
    for arr in (rgb_arr, hsv_arr):
        for channel in range(3):
            hist, _ = np.histogram(
                arr[:, :, channel],
                bins=HIST_BINS,
                range=(0, 256),
                density=True,
            )
            hist_features.extend(hist.astype(np.float32))

    stat = ImageStat.Stat(rgb)
    means = np.asarray(stat.mean, dtype=np.float32) / 255.0
    stddev = np.asarray(stat.stddev, dtype=np.float32) / 255.0

    features = np.concatenate(
        [
            pixels,
            np.asarray(hist_features, dtype=np.float32),
            means,
            stddev,
        ]
    )
    return features.reshape(1, -1)


def predict(payload, image: Image.Image):
    model = payload['model']
    features = extract_features(image)
    if hasattr(model, 'decision_function'):
        scores = np.asarray(model.decision_function(features), dtype=np.float64)
        scores = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = (exp_scores / np.sum(exp_scores, axis=1, keepdims=True))[0]
    else:
        probs = model.predict_proba(features)[0]
    top_idx = int(np.argmax(probs))
    return top_idx, probs


st.title('Tomato Leaf Disease Classification')
st.caption('Lightweight Streamlit endpoint for tomato leaf disease inference')

model_path = st.text_input('Model path (.pkl)', value=DEFAULT_MODEL_PATH)
payload = load_model(model_path)

if payload is None:
    st.warning(
        f'Model file not found at `{model_path}`. '
        'Run `python scripts/train_streamlit_model.py` locally and commit the generated model to enable prediction.'
    )
else:
    class_names = payload['classes']

uploaded = st.file_uploader('Upload tomato leaf image', type=['jpg', 'jpeg', 'png'])

if uploaded is not None:
    img = Image.open(uploaded)
    st.image(img, caption='Input image', use_container_width=True)

    if payload is not None:
        idx, probs = predict(payload, img)

        st.subheader('Prediction')
        st.success(f'Class: `{class_names[idx]}`')
        st.write(f'Confidence: **{probs[idx] * 100:.2f}%**')

        st.subheader('Class probabilities')
        prob_table = {cls: float(p) for cls, p in zip(class_names, probs)}
        st.bar_chart(prob_table)

        with st.expander('Raw probability values'):
            st.json(prob_table)

st.markdown('---')
st.markdown(
    'Recommended run command: `streamlit run streamlit_app/app.py`  '
    'Model expected at: `models/tomato_leaf_model.pkl`'
)
