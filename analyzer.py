import pandas as pd

class DataAnalyzer:

    def __init__(self, df):
        self.df = df

    # Información general del dataset
    def info_dataset(self):
        return self.df.dtypes

    # Conteo de valores nulos
    def valores_nulos(self):
        return self.df.isnull().sum()

    # Variables numéricas
    def variables_numericas(self):
        return self.df.select_dtypes(include='number').columns.tolist()

    # Variables categóricas
    def variables_categoricas(self):
        return self.df.select_dtypes(include='object').columns.tolist()

    # Estadísticas descriptivas
    def estadisticas_descriptivas(self):
        return self.df.describe()

    # Media
    def media(self):
        return self.df.mean(numeric_only=True)

    # Mediana
    def mediana(self):
        return self.df.median(numeric_only=True)

    # Moda
    def moda(self):
        return self.df.mode().iloc[0]