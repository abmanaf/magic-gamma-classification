from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


def get_models():
    return {
        "logistic_regression": LogisticRegression(random_state=42),
        "svm": SVC(random_state=42),
        "knn": KNeighborsClassifier(n_neighbors=5),
    }
