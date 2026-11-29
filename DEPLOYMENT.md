# Free Streamlit deployment

This package is prepared for Streamlit Community Cloud. The bundled demo model is included so the app can start immediately. The larger research-training dependencies are intentionally excluded from the website requirements.

## GitHub
1. Create a public GitHub repository.
2. Upload the contents of this folder (not the enclosing folder).
3. Confirm `app.py`, `src/`, `models/demo_model.joblib`, `requirements.txt`, and `.streamlit/config.toml` appear in the repository.

## Streamlit Community Cloud
1. Visit https://share.streamlit.io/ and sign in with GitHub.
2. Choose Create app.
3. Select your repository and branch (`main`).
4. Set Main file path to `app.py`.
5. Deploy.

The app currently uses the curated demo model unless a trained `models/tfidf_logreg.joblib` is supplied. Do not report demo scores as research metrics.
