# Beyond Literal Meaning AI — V2

Interactive NLP project that classifies text into four project-specific categories: SAD/DISTRESSED, AMUSED/LAUGHING, SARCASTIC/IRONIC, and NEUTRAL. Inputs may be sentences, paragraphs, emojis, or conversation context.

## Important status distinction
The bundled model is a **demo model trained on curated examples** to make the interface testable. It is not a valid research result and must not be used as final metrics. The full public-dataset build and research baseline require internet access and a dataset download run. The project label mapping is noisy and not an official equivalence of dataset labels.

## Run the website locally
1. Install Python 3.10+
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

The app runs with the demo model if no research model exists. When `models/tfidf_logreg.joblib` exists, it automatically prioritizes the public-data model. The interface warns when demo mode is active.

## Public dataset training
Run these commands from the project root (Colab or local Python with internet):
```bash
python src/build_dataset.py
python src/train_baseline.py
python src/evaluate_longform.py
```
The data builder uses GoEmotions and TweetEval-Irony. It drops ambiguous mapped GoEmotions rows and documents that TweetEval non-irony is mapped to Neutral, a simplification. Review `data/mapped_training_data.csv`, label counts, source splits, and dataset licensing before final submission.

## Optional transformer
In Colab with GPU: `python src/train_transformer.py`. This is a slower DistilBERT experiment. Do not compare it to baseline unless split and test rows are equivalent.

## Website features
- Emoji-friendly text input, paragraph input, chunk-level prediction
- Text-only and context-assisted modes
- Optional text-only vs context-assisted comparison
- Category score chart
- Demonstration examples

## Deployment
See `DEPLOYMENT.md`. Streamlit Community Cloud deploys from GitHub. Commit `app.py`, `src/`, `models/demo_model.joblib`, `requirements.txt`, and `.streamlit/config.toml`. Keep raw datasets, private data and large model checkpoints out of Git unless appropriate.

## Report artifacts
The training scripts write metrics, classification report, predictions, source/length summaries and confusion matrix to `reports/`. No result is reported here until the scripts actually run.

## Ethics/limitations
This is not a clinical or psychological assessment. Emotions are subjective and culturally/contextually dependent. A label is a model prediction, not a fact about the author. Avoid entering sensitive private conversations into public deployments.
