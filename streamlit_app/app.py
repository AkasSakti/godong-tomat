import os
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title='Tomato Leaf Disease Classifier', page_icon=':tomato:', layout='centered')

CLASS_NAMES = [
    'Tomato_Early_blight',
    'Tomato_Healthy',
    'Tomato_leaf_late_blight',
    'Tomato_leaf_yellow_curl_virus',
    'Tomato_mold_leaf',
    'Tomato_septora_leaf_spot',
]

DEFAULT_MODEL_PATH = os.path.join('models', 'tomato_model.keras')

@st.cache_resource
def load_model(model_path: str):
    if not os.path.exists(model_path):
        return None
    import tensorflow as tf

    return tf.keras.models.load_model(model_path)


def preprocess_image(image: Image.Image, size=(224, 224)):
    image = image.convert('RGB').resize(size)
    arr = np.asarray(image, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    return arr


def predict(model, image_array):
    probs = model.predict(image_array, verbose=0)[0]
    top_idx = int(np.argmax(probs))
    return top_idx, probs


st.title('Tomato Leaf Disease Classification')
st.caption('EfficientNetB0 Streamlit endpoint (inference-ready)')

model_path = st.text_input('Model path (.keras)', value=DEFAULT_MODEL_PATH)
model = load_model(model_path)

if model is None:
    st.warning(
        f'Model file not found at `{model_path}`. '
        'Place your trained EfficientNetB0 model there to enable prediction.'
    )

uploaded = st.file_uploader('Upload tomato leaf image', type=['jpg', 'jpeg', 'png'])

if uploaded is not None:
    img = Image.open(uploaded)
    st.image(img, caption='Input image', use_container_width=True)

    if model is not None:
        x = preprocess_image(img, size=(224, 224))
        idx, probs = predict(model, x)

        st.subheader('Prediction')
        st.success(f'Class: `{CLASS_NAMES[idx]}`')
        st.write(f'Confidence: **{probs[idx] * 100:.2f}%**')

        st.subheader('Class probabilities')
        prob_table = {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)}
        st.bar_chart(prob_table)

        with st.expander('Raw probability values'):
            st.json(prob_table)

st.markdown('---')
st.markdown(
    'Recommended run command: `streamlit run streamlit_app/app.py`  '
    'Model expected at: `models/tomato_model.keras`'
)
