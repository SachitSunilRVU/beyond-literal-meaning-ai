"""Context-assisted prediction is a transparent concatenation baseline, not a true dialogue transformer."""
from .predict import predict

def predict_with_context(model, text, context="", situation=""):
    parts = []
    if context.strip(): parts.append("Conversation context: " + context.strip())
    if situation.strip(): parts.append("Situation: " + situation.strip())
    parts.append("Target text: " + text.strip())
    return predict(model, "\n".join(parts))
