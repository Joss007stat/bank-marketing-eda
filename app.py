import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from analyzer import DataAnalyzer

st.set_page_config(page_title="Bank Marketing EDA", layout="wide")

st.sidebar.title("Menú de navegación")

menu = st.sidebar.selectbox(
    "Selecciona una sección",
    ["Home", "Cargar Dataset", "EDA", "Conclusiones"]
)

# ---------------- HOME ----------------

if menu == "Home":

    st.title("Análisis Exploratorio - Bank Marketing Dataset")

    st.write("""
    Esta aplicación permite realizar un **Análisis Exploratorio de Datos (EDA)** 
    sobre el dataset de campañas de marketing de una institución financiera.
    """)

    st.subheader("Autor")

    st.write("Nombre: Jose Quichiz Ramirez")
    st.write("Curso: Python para Analytics")
    st.write("Año: 2026")

    st.subheader("Tecnologías utilizadas")

    st.write("""
    - Python
    - Pandas
    - Streamlit
    - Matplotlib
    - Seaborn
    """)

# ---------------- CARGA DATASET ----------------

elif menu == "Cargar Dataset":

    st.title("Carga del Dataset")

    archivo = st.file_uploader("Sube el archivo CSV", type=["csv"])

    if archivo is not None:

        df = pd.read_csv(archivo, sep=";")

        st.success("Dataset cargado correctamente")

        st.subheader("Vista previa")

        st.dataframe(df.head())

        filas, columnas = df.shape

        st.write(f"Filas: {filas}")
        st.write(f"Columnas: {columnas}")

# ---------------- EDA ----------------

elif menu == "EDA":

    st.title("Análisis Exploratorio de Datos")

    archivo = st.file_uploader("Carga el dataset para análisis", type=["csv"])

    if archivo is not None:

        df = pd.read_csv(archivo, sep=";")

        analyzer = DataAnalyzer(df)

        tabs = st.tabs([
            "Información",
            "Estadísticas",
            "Distribuciones",
            "Variables categóricas",
            "Análisis interactivo"
        ])

        # TAB 1
        with tabs[0]:

            st.subheader("Tipos de datos")

            st.dataframe(df.dtypes)

            st.subheader("Valores nulos")

            st.dataframe(analyzer.valores_nulos())

        # TAB 2
        with tabs[1]:

            st.subheader("Estadísticas descriptivas")

            st.dataframe(analyzer.estadisticas_descriptivas())

        # TAB 3
        with tabs[2]:

            st.subheader("Distribución de variables numéricas")

            numericas = df.select_dtypes(include="number").columns.tolist()

            variable = st.selectbox("Selecciona variable numérica", numericas)

            if variable:

                fig, ax = plt.subplots()

                sns.histplot(df[variable], kde=True, ax=ax)

                st.pyplot(fig)

        # TAB 4
        with tabs[3]:

            st.subheader("Variables categóricas")

            categoricas = analyzer.variables_categoricas()

            variable = st.selectbox("Selecciona variable categórica", categoricas)

            if variable:

                conteo = df[variable].value_counts()

                fig, ax = plt.subplots()

                sns.barplot(x=conteo.index, y=conteo.values, ax=ax)

                plt.xticks(rotation=45)

                st.pyplot(fig)

                plt.xticks(rotation=45)

                st.pyplot(fig)

        # TAB 5
        with tabs[4]:

            st.subheader("Análisis interactivo")

            columnas = st.multiselect("Selecciona columnas", df.columns)

            if columnas:

                st.dataframe(df[columnas].describe())

    else:

        st.warning("Carga el dataset primero")

# ---------------- CONCLUSIONES ----------------

elif menu == "Conclusiones":

    st.title("Conclusiones del análisis")

    st.write("""
    1. La duración de la llamada parece tener relación con la aceptación de la campaña.

    2. Algunas variables categóricas como educación y tipo de contacto muestran diferencias en la respuesta de los clientes.

    3. La mayoría de variables numéricas presentan distribuciones asimétricas.

    4. El análisis exploratorio permite identificar patrones útiles para estrategias de marketing.

    5. Este análisis puede servir como base para futuros modelos predictivos.
    """)