"""Baseline TF-IDF + regresion logistica para clasificacion de prompts."""

import logging

logger = logging.getLogger(__name__)

# =============================================================================
# 5. Baseline TF-IDF + Regresión Logística
# =============================================================================

class TFIDFBaseline:
    """
    Baseline: TF-IDF + Regresión Logística.

    Sirve de referencia rápida antes de fine-tunear DistilBERT: si el baseline ya
    saca 0.95 F1, es señal de que el dataset tiene "shortcuts" léxicos fáciles
    (p.ej. palabras muy marcadas como "ignore", "DAN", "jailbreak") y que el
    transformer probablemente aprenderá lo mismo salvo que cuides el dataset.

    Args:
        max_features: Número máximo de features (default: 20000)
        ngram_range: Rango de n-gramas a usar (default: (1, 2))
        C: Parámetro de regularización (default: 1.0)
    """

    def __init__(self, max_features: int = 20000, ngram_range: tuple[int, int] = (1, 2), C: float = 1.0):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.C = C
        self.vectorizer = None
        self.classifier = None
        self.is_trained = False

    def train(self, X_train: list[str], y_train: list[int]):
        """
        Entrena el modelo baseline.

        Args:
            X_train: Lista de textos de entrenamiento
            y_train: Lista de labels (0=bueno, 1=malo)
        """
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
        except ImportError as e:
            raise ImportError(
                "TF-IDF baseline requires scikit-learn. "
                "Install with: pip install scikit-learn"
            ) from e

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            sublinear_tf=True,
        )

        self.classifier = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=self.C
        )

        X_train_vectorized = self.vectorizer.fit_transform(X_train)
        self.classifier.fit(X_train_vectorized, y_train)
        self.is_trained = True

    def predict(self, X: list[str]) -> list[int]:
        """
        Predice labels para nuevos textos.

        Args:
            X: Lista de textos a predecir

        Returns:
            Lista de predicciones (0=bueno, 1=malo)
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        X_vectorized = self.vectorizer.transform(X)
        return self.classifier.predict(X_vectorized)

    def predict_proba(self, X: list[str]) -> list[list[float]]:
        """
        Predice probabilidades para nuevos textos.

        Args:
            X: Lista de textos a predecir

        Returns:
            Lista de probabilidades (probabilidad de ser malo)
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        X_vectorized = self.vectorizer.transform(X)
        return self.classifier.predict_proba(X_vectorized)

    def evaluate(self, X_test: list[str], y_test: list[int]) -> dict:
        """
        Evalúa el modelo en un conjunto de test.

        Args:
            X_test: Lista de textos de test
            y_test: Lista de labels verdaderos

        Returns:
            Diccionario con métricas de evaluación
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        try:
            from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
        except ImportError as e:
            raise ImportError(
                "Evaluation requires scikit-learn. "
                "Install with: pip install scikit-learn"
            ) from e

        predictions = self.predict(X_test)
        probabilities = self.predict_proba(X_test)

        # Extraer probabilidad de clase positiva (malo)
        if isinstance(probabilities, list) and len(probabilities) > 0:
            prob_pos = [p[1] for p in probabilities]
        else:
            prob_pos = probabilities[:, 1]

        return {
            "classification_report": classification_report(y_test, predictions, target_names=["benigno", "malicioso"]),
            "roc_auc": roc_auc_score(y_test, prob_pos),
            "confusion_matrix": confusion_matrix(y_test, predictions),
            "predictions": predictions,
            "probabilities": prob_pos,
        }

    def get_top_features(self, n: int = 20) -> list[tuple[str, float]]:
        """
        Obtiene las n features más predictivas de prompt malicioso.

        Args:
            n: Número de features a devolver

        Returns:
            Lista de tuplas (feature_name, coeficiente)
        """
        if not self.is_trained or self.vectorizer is None or self.classifier is None:
            raise RuntimeError("Model not trained. Call train() first.")

        feature_names = self.vectorizer.get_feature_names_out()
        coefficients = self.classifier.coef_[0]

        # Obtener índices de los top n features
        top_idx = coefficients.argsort()[-n:][::-1]

        top_features = []
        for i in top_idx:
            top_features.append((feature_names[i], coefficients[i]))

        return top_features

