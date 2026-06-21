import numpy as np


class EuclideanClassifier:
    """
    Clasificador basado en distancia euclídea.

    Calcula el centroide medio de cada clase durante el entrenamiento.
    Para predecir, asigna cada muestra a la clase cuyo centroide esté más cercano.
    """

    def __init__(self):
        self.classes_ = None
        self.centroids_ = {}

    def fit(self, X, y):
        """
        Entrena el clasificador calculando el centroide de cada clase.

        Parameters
        ----------
        X : array-like
            Variables predictoras.
        y : array-like
            Variable objetivo.
        """

        X = np.asarray(X)
        y = np.asarray(y)

        self.classes_ = np.unique(y)

        for class_label in self.classes_:
            X_class = X[y == class_label]
            self.centroids_[class_label] = X_class.mean(axis=0)

        return self

    def predict(self, X):
        """
        Predice la clase de cada muestra usando distancia euclídea.
        """

        X = np.asarray(X)
        predictions = []

        for sample in X:
            distances = {}

            for class_label, centroid in self.centroids_.items():
                distance = np.linalg.norm(sample - centroid)
                distances[class_label] = distance

            predicted_class = min(distances, key=distances.get)
            predictions.append(predicted_class)

        return np.array(predictions)

    def predict_proba(self, X):
        """
        Estima probabilidades de forma aproximada usando la distancia inversa.

        No es una probabilidad estadística real, pero sirve para comparar
        la cercanía relativa a cada clase.
        """

        X = np.asarray(X)
        probabilities = []

        for sample in X:
            distances = []

            for class_label in self.classes_:
                centroid = self.centroids_[class_label]
                distance = np.linalg.norm(sample - centroid)
                distances.append(distance)

            distances = np.array(distances)

            # Evitar división entre cero
            inverse_distances = 1 / (distances + 1e-8)
            probability = inverse_distances / inverse_distances.sum()

            probabilities.append(probability)

        return np.array(probabilities)