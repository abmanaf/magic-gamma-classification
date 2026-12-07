from sklearn.metrics import classification_report, confusion_matrix


def evaluate(model, X, y, name="model"):
    preds = model.predict(X)
    print(f"[{name}] accuracy: {model.score(X, y):.4f}")
    print(classification_report(y, preds))
    print(confusion_matrix(y, preds))
    return preds
