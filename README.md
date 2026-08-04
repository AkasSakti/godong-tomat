# godong-tomat

Tomato leaf disease classifier with a lightweight Streamlit deployment model.

## Run locally

```bash
pip install -r requirements.txt
python scripts/train_streamlit_model.py
streamlit run streamlit_app/app.py
```

The deployable model is saved to `models/tomato_leaf_model.joblib`.
