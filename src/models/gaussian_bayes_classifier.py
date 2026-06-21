import numpy as np


class GaussianBayesClassifier:
    """
    Clasificador bayesiano gaussiano regularizado.

    Asume que las variables de cada clase siguen una distribución gaussiana.
    Usa regularización para evitar divisiones entre cero o varianzas muy pequeñas.
    """

    def __init__(self, regularization=1e-6):
        self.regularization = regularization
        self.classes_ = None
        self.means_ = {}
        self.variances_ = {}
        self.priors_ = {}

    def fit(self, X, y):
        """
        Entrena el clasificador calculando medias, varianzas y probabilidades
        a priori de cada clase.
        """

        X = np.asarray(X)
        y = np.asarray(y)

        self.classes_ = np.unique(y)

        for class_label in self.classes_:
            X_class = X[y == class_label]

            self.means_[class_label] = X_class.mean(axis=0)
            self.variances_[class_label] = X_class.var(axis=0) + self.regularization
            self.priors_[class_label] = X_class.shape[0] / X.shape[0]

        return self

    def _log_gaussian_probability(self, X, class_label):
        """
        Calcula la log-probabilidad gaussiana para una clase.
        Se trabaja con logaritmos para mejorar estabilidad numérica.
        """

        mean = self.means_[class_label]
        variance = self.variances_[class_label]

        log_prob = -0.5 * np.sum(
            np.log(2 * np.pi * variance) + ((X - mean) ** 2) / variance,
            axis=1
        )

        return log_prob

    def predict_log_proba(self, X):
        """
        Calcula log-probabilidades para cada clase.
        """

        X = np.asarray(X)
        log_probabilities = []

        for class_label in self.classes_:
            log_prior = np.log(self.priors_[class_label])
            log_likelihood = self._log_gaussian_probability(X, class_label)
            log_probabilities.append(log_prior + log_likelihood)

        return np.vstack(log_probabilities).T

    def predict_proba(self, X):
        """
        Convierte log-probabilidades en probabilidades normalizadas.
        """

        log_probabilities = self.predict_log_proba(X)

        # Estabilidad numérica
        max_log = np.max(log_probabilities, axis=1, keepdims=True)
        exp_values = np.exp(log_probabilities - max_log)

        probabilities = exp_values / exp_values.sum(axis=1, keepdims=True)

        return probabilities

    def predict(self, X):
        """
        Predice la clase más probable para cada muestra.
        """

        probabilities = self.predict_proba(X)
        class_indices = np.argmax(probabilities, axis=1)

        return self.classes_[class_indices]