# %%
"""

>> Objetivos de la actividad:

* Valores faltantes (con missingno)                                             LISTO + LIMPIEZA
? Eliminación de valores atípicos (IQR) con diagramas de caja antes/después     LISTO 
* Parcelas de distribución con tendencia central, asimetría, curtosis           LISTO
? Codificación (OrdinalEncoder & OneHotEncoder)
* Matriz de correlación y variables más correlacionadas
? PCA (después del escalado)
* División de entrenamiento/prueba/validación
? Clasificación: Red neuronal (MLP) y árbol de decisión
* Agrupación para segmentación
? Exportación de informes en PDF con todos los gráficos + sus conclusiones


"""

# %% [markdown]
# # Objetivos de la actividad:
# 
# 1. Valores faltantes (con missingno)                                         
# 2. Eliminación de valores atípicos (IQR) con diagramas de caja antes/después     
# 3. Parcelas de distribución con tendencia central, asimetría, curtosis           
# 4. Codificación (OrdinalEncoder & OneHotEncoder)
# 5. Matriz de correlación y variables más correlacionadas
# 6. PCA (después del escalado)
# 7. División de entrenamiento/prueba/validación
# 8. Clasificación: Red neuronal (MLP) y árbol de decisión
# 9. Agrupación para segmentación
# 10. Exportación de informes en PDF con todos los gráficos + sus conclusiones
# 

# %% [markdown]
# # Imports importantes

# %%
#>> Útilidades generales 
import os, re, json
#? os: Interacción con el sistema operativo: rutas de archivos, crear/borrar directorios, ejecutar comandos.
#* re: Expresiones regulares: buscar, reemplazar y validar patrones en cadenas de texto para su correcto ingreso.
#? json: Leer y escribir archivos en formato JSON (utilizado en APIs y configuración).

from datetime import datetime
#* datetime: Manejo de fechas y horas (crear, formatear, calcular diferencias, etc).

#>> Manipulación y análisis de datos
import numpy as np
#? numpy: Cálculo numérico eficiente con arreglos y operaciones vectorizadas (motor matemático detras de pandas
#? sklearn, etc).

import pandas as pd
#* pandas: Manejo y análisis de datos en tablas (Dataframe) o columnas (Series). También para limpieza,
#* transformación y análisis de datasets.

#>> Visualización 
import matplotlib.pyplot as plt
#? matplotlib.pyplot: Graficar datos (líneas, barras, histogramas, scatter, etc.).
#? Muy utilizado por análisis exploratorio.
#>> Qué es un análisis exploratorio?
#* Enfoque para examinar conjuntos de datos con el fin de descubrir patrones, identificar relaciones
#* detectar anomalías (outliers, atípicos), comprender catacterísticas principales de los datos. 

#>> Procesamiento y modelado para ML
from sklearn.compose import ColumnTransformer
#? Aplicar transformaciones distintas a diferentes columnas de un Dataframe.
#? ej: Normalizar columnas numéricas y codificar categóricas en un mismo paso.

from sklearn.pipeline import Pipeline, make_pipeline
#* Pipeline: encadena pasos de preprocesamiento + modelo con nombres definidos.
#? make_pipeline: hace lo mismo pero asigna nombres automáticos.

from sklearn.impute import SimpleImputer
#* Completa valores faltantes (NaN) con media, mediana, moda u otro valor.

from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
#? OneHotEncoder: Codificar variables categóricas en columnas binarias.
#? rojo/azul/verde -> 001, 101, 111.
"""
    >> Para qué se usan RobustScaler y StandardScaler?

    * Utilizadas para que todas las variables numéricas estén a una escala comparable,
    * lo que permite que los algoritmos aprendan mejor, más rápido y sin sesgos hacia
    #* variables "grandes".

    >> RobustScaler

    * Uso: solo si los datos son "normales", sin valores extremos raros.
    * Fin: dar media = 0, y varianza = 1 a todas las columnas.
    * Ideal para: regresión (dependencia de datos), SVM (vectores),
    * PCA (análisis de componentes principales), redes neuronales.

    #>> StandardScaler

    * Uso: cuando tienes outliers que distorsionan los datos.
    * Fin: centrar en la mediana y escalar con el rango intercuartílico (IQR)
    * Ideal para: datasets con ruido fuerte, ingresos, precios, etc.

    #? Ruido en datos: datos corruptos, distorsionados o con una baja relación señal-ruido.

    #? IQR: Medida de variabilidad estadística que representa la dispersión del 50%
    #? central de un conjunto de datos (Lo que hay entre el Quartil 1 y 3).

"""
from sklearn.base import BaseEstimator, TransformerMixin
#? BaseEstimator: base que da manejo de patámetros y consistencia
#? TransformerMixin: añade el método .fit_transform() automático.
#* Juntos: sirven para transformadores perosnalizados que funciona igual que los nativos de scikit-learn.


print("Todo funca :D")

# %% [markdown]
# # Extracción y verificación del archivo csv

# %%

#>> Verificamos la existencia del csv

ruta_csv = "customer_behavior.csv"
assert os.path.exists(ruta_csv), f"El archivo {ruta_csv} no existe >:C"
print("Si existe :D")

#* Tomamos la ruta especificada para leer el archivo csv y leerlo como un Dataframe mediante pandas.
#* En este caso, se utiliza la separación por ";", ya que así se separan las columnas en el csv.
df = pd.read_csv(ruta_csv, sep=",")

df.head(10) #? Imprimimos los primeros 5 registros.

# %% [markdown]
# # Aplicamos Análisis Exploratorio de Datos (EDA)

# %%


#>> Utilidades rápidas de EDA

def revision_rapida(df: pd.DataFrame, n=5):
    print("Shape", df.shape, "\n") #* Mostramos el tamaño del dataframe (filas y columnas)
    print("DTypes:")
    print(df.dtypes, "\n") #* Mostramos qué tipo de dato almacena cada columna del dataframe
    print("Head:")
    display(df.head(n)) #* Mostramos los primeros 5 elementos del dataframe (la candidad de elementos es configurable).
    #? display(): similar a print, con la diferencia que esta no muestra
    #? la información en texto plano, si no que la muestra con más elementos visuales.
    #? Es ideal para entornos interactivos como JupyterNotebook.
    print("\nPorción faltante por columna:")
    display(df.isna().mean().sort_values(ascending=False).to_frame("Porcetaje faltante") * 100)


revision_rapida(df, 10)

# %% [markdown]
# # Realizamos un análisis estadístico general por atributo/columna

# %%
df.describe().T

# %% [markdown]
# # 1. Valores faltantes missigno
# 
# ## ¿Qué muestra el missigno?
# 
# * En este caso, se utiliza para ver los valores faltantes. Las rayas blancas muestran
# * en qué parte en concreto faltan datos.

# %%

#>> Mostrar valores faltantes con missigno

import missingno as mnso

"""
    >> ¿Qué muestra el missigno?

    * En este caso, se utiliza para ver los valores faltantes. Las rayas blancas muestran
    * en qué parte en concreto faltan datos.
"""

mnso.matrix(df)
print("Valores faltantes por columna")
plt.show()

print("Valores numéricos faltantes por columna")
num_cols = df.select_dtypes(include='number')
mnso.matrix(num_cols)
plt.show()

print("Valores categóricos faltantes por columna")
cat_cols = df.select_dtypes(exclude='number')
mnso.matrix(cat_cols)
plt.show()


# %% [markdown]
# # Métodos para transformación de datos (laboratorios)

# %%

#! Métodos extraídos del código del lab4

#>> Creamos un diccionario con los tipos de datos que queremos por columna
EXPECTED_SCHEMA = {
    "customer_id": "Int64",
    "age": "Float64",                  
    "income_clp": "Float64",
    "sessions_per_week": "Float64",
    "avg_session_minutes": "Float64",
    "support_tickets": "Float64",
    "satisfaction_score": "Float64",
    "country": "string",                
    "gender": "string",             
    "education_level": "string",
    "signup_date": "string",
    "churn": "Int64"
}

"""
customer_id              int64
age                    float64
income_clp             float64
sessions_per_week      float64
avg_session_minutes    float64
support_tickets        float64
satisfaction_score     float64
country                 object
gender                  object
education_level         object
signup_date             object
churn                    int64
"""
def aseguraTipoDatosDeseados(df: pd.DataFrame, schema: dict = EXPECTED_SCHEMA) -> pd.DataFrame:
    df = df.copy()
    for c in df.select_dtypes(include=["bool"]).columns:
        df[c] = df[c].astype("Int64")
    for c, t in schema.items():
        if c in df.columns:
            try:
                df[c] = df[c].astype(t)
            except Exception:
                df[c] = pd.to_numeric(df[c], errors="coerce") if t != "string" else df[c].astype("string")
    return df


def normalizacionStrings(df: pd.DataFrame, cols=("Direccion",)) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = (
                df[c]
                .astype("string")
                .str.replace(r"\s+", " ", regex=True) #busca con una expresión regular todos los casos donde haya uno o más espacios en blanco consecutivos (\s+ incluye espacios, tabulaciones, saltos de línea, etc.) y los reemplaza por un único espacio " ".
                .str.strip() #Por defecto elimina espacios, tabulaciones y saltos de línea en los extremos (izquierda y derecha). No afecta los espacios dentro del texto.
                .str.upper()
            )
    return df

def eliminacionDuplicados(df: pd.DataFrame, subset=None) -> pd.DataFrame:
    df = df.copy()
    if subset is None:
        subset = [c for c in df.columns if c != "customer_id"]
    return df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True) #Busca filas duplicadas considerando solo las columnas definidas en subset. 
    #Si encuentra duplicados, conserva la primera aparición y elimina las demás.
    #Reinicia el índice del DataFrame para que quede ordenado desde 0, 1, 2, … después de eliminar filas. El parámetro drop=True evita que el índice antiguo quede como una columna extra.

def eliminarNulos(df: pd.DataFrame, umbral_col: float = 0.5) -> pd.DataFrame:
    #umbral_col : float Proporción máxima de nulos permitida en una columna (0–1). Si una columna tiene más nulos que este valor, se elimina.
    df = df.copy()
    df = df.dropna(axis=1, thresh=int(len(df) * (1 - umbral_col))) #thresh define el mínimo número de valores NO nulos requeridos para que la columna se conserve.
    df = df.dropna(axis=0) #axis 0 la eliminacion se hace por filas
    return df

# %% [markdown]
# # Métodos para transformación de datos (Data minning toolkit)

# %%

#! Métodos extraìdos del data minning toolkit

#>> Limpieza de textos y tipos

"""
    >> ¿Qué hace el método clean_text_series?

    * 1. Convierte todos los valores a cadena de texto.
    * 2. Remplaza múltiples espacios en blanco (tabulaciones, saltos de línea, espacios repetidos) por un único espacio.
    * 3. Elimina los espacios al inicio y al final de cada string.

    >> s.astype(str)
    *   Convierte todos los valores de la serie a tipo "str".
    *   Esto evita errores si había números, NaN, etc.
    *   Ejemplo: [1, None, "hola"] -> ["1", "nan", "hola"].

    >> .str.replace(r"\s+", " ", regex=True)
    *   Usa expresiones regulares para buscar \s+ (uno o más espacios en blanco, incluyendo \t, \n, etc.).
    *   Los reemplaza por " ".
    *   Ej: "Hola    \nmundo" -> "Hola mundo".

    >> .str.strip())
    *   Elimina espacios al principio y al final de cada string.
    *   Ejemplo: "  Hola mundo " -> "Hola mundo".
"""

def clean_text_series(s: pd.Series) -> pd.Series:
    #* Normaliza espacios y capitaliza palabras. *#
    return (s.astype(str)
              .str.replace(r"\s+", " ", regex=True)
              .str.strip())

#>> Ejemplo aplicando el método
s_ejempl0 = pd.Series(["   hola   mundo  ", "Python\t es   genial", None])
print(clean_text_series(s_ejempl0))

#>> Convierte la primera letra de cada palabra a mayúscula y el resto en minúscula
def to_title(s: pd.Series) -> pd.Series:
    return clean_text_series(s).str.title()

s_ejempl1 = pd.Series(["   hola   MUNDO  ", "python es GENIAL"])
print(to_title(s_ejempl1))

#>> Transforma todo a mayúsculas.
def to_upper(s: pd.Series) -> pd.Series:
    return clean_text_series(s).str.upper()

s_ejempl2 = pd.Series(["   hola   MUNDO  ", "python es GENIAL"])
print(to_upper(s_ejempl2))

#>> Sets con los tipos de booleanos en string 
TEXT_TRUE = {'yes','si','true','1','t','y','verdadero'}
TEXT_FALSE = {'no','false','0','f','n','falso'}

"""
    >> ¿Qué hace to_bool_series?

    * Este método toma un Series con valores booleanos (1, 0) como texto y los transforma
    * a tipos booleanos manejables para Python (True, False).
"""

def to_bool_series(s: pd.Series) -> pd.Series:
    #* Creamos una función de mapeo interna para aplicar la transformación a cada elemento
    #* del Series.
    def _map_one(x):
        #* Verificamos que el elemento seleccionado no sea None o
        #* un Vacío.
        if pd.isna(x) or str(x).strip() == "":
            return np.nan #* Se retorna un np.nan en caso de que si.
        #* En caso de que no ...
        v = str(x).strip().lower()
        #? str(x): transformamos a string el elemento del Series
        #? .strip(): eliminamos los espacios inecesarios de las esquinas.
        #? .lower(): lo transformamos a minúsculas.

        #* Verificamos si el carácter se encuentra en los Sets de True o False.
        if v in TEXT_TRUE: return True #? Si se encuentra aquí --> devolvemos True
        if v in TEXT_FALSE: return False #? Si se encuentra aquí --> devolvemos False
        return np.nan #? Si no, devolvemos np.nan.
    return s.map(_map_one) #* Aplicamos la transformación a cada uno de los elementos del Series.



#! Versión antigua
def to_datetime_series(s: pd.Series, dayfirst=True) -> pd.Series:
    #* Convierte a datetime, invalida raro => NaT.

    #* Transforma cada elemento del Series, con fechas en formato String, a fechas formato datetime.
    return pd.to_datetime(s,                    #? Series a utilizar
                           errors="coerce",     #* Retorna un NaT en caso que la fecha no sea en un formato indicado.
                             dayfirst=dayfirst)     #? Utiliza formato DD/MM/YYYY (Chile) en vez de MM/DD/YYYY (NorthAmerica)

#! Versión nueva :D

from dateutil import parser 
#? Utilizamos el componente "parser" de la librería "dateutil" para poder transformar fechas en
#? string a datetime sin importar que timpo de formato que utilice la fecha.

def to_datetime_seriesV2(s: pd.Series, dayfirst=True) -> pd.Series:
    
    """
        ? Al series le aplicamos el método map para amplicar una función lambda a cada 
        ? elemento del Series.

        >> ¿Qué hace la función lambda?
        * 1- La función lambda verifica que la fecha no sea None, NaN o NaT.
        * 2- También, utilizamos el método "parse" para transformar las fechas a datetime.
        * 3- Si hay ambigüedad en el orden del día o mes, se tomará el primer valor como día
        * y el resto como mes. Esto solo en caso que el mes tenga sentido, ya que si el més es,
        * por ejemplo "15", este se contará como día y el día se contará como mes.

        ? La aplicación de este proceso fue con el fin de mantener la mayor cantidad de fechas posibles,
        ? debido a que al eliminar los valores nulos de todo el dataframe ya se eliminó gran parte
        ? de los registros.
    """
    return s.map(lambda x: parser.parse(x, dayfirst=True) if pd.notnull(x) else pd.NaT)

def parse_numeric_from_string(s: pd.Series) -> pd.Series:
    #* Extrae el primer número de un string (útil en columnas mixtas).

    #* Función a aplicar en cada elemento
    def _one(x):
        if pd.isna(x): return np.nan #* Si x == None --> np.nan
        m = re.search(r"[-+]?\d*\.?\d+", str(x).replace(",", "."))
        return float(m.group()) if m else np.nan
    return s.map(_one)


def parse_percent_series(s: pd.Series) -> pd.Series:
    """'85%' -> 0.85 ; valores fuera de [0,1] => NaN"""
    def _one(x):
        if pd.isna(x) or str(x).strip() == "": return np.nan
        v = str(x).strip().replace(",", ".")
        if v.endswith("%"):
            try: return float(v[:-1]) / 100.0
            except: return np.nan
        try:
            f = float(v)
            return f if 0.0 <= f <= 1.0 else np.nan
        except:
            return np.nan
    return s.map(_one)

def parse_money_series(s: pd.Series) -> pd.Series:
    """
    Convierte formatos tipo 'CLP 450.000', '450k', '1,200,000', 'N/A' a número (CLP).
    Reglas: '450k' => 450000.
    """
    def _one(x):
        if pd.isna(x): return np.nan
        raw = str(x).strip()
        if raw == "" or raw.upper() in {"N/A", "NA", "NONE"}:
            return np.nan

print("Métodos de limpieza cargados")


# %% [markdown]
# # Proceso de limpieza

# %%

#>> Proceso de limpieza

"""
    >> Objetivos 13-09-2025
    ? Dejar las fechas en el formato adecuado (datetime y dd/mm/YYYY)
    * Transformar la columna "churn" de 0/1 a True/False
    ? Conluir con la limpieza total del dataframe.
    
    ! Completado :D !!!!

Columnas objetivo
signup_date string[python]
churn       Int64

"""

def clean_clients_df(df: pd.DataFrame) -> pd.DataFrame:
    df = aseguraTipoDatosDeseados(df) #* Primero, nos aseguramos que las columnas tengan el tipo de dato correcto
    df = eliminacionDuplicados(df) #? eliminamos registros duplicados
    df = eliminarNulos(df) #* eliminamos registros con valores núlos
    df = df.reset_index(drop=True) #? reseteamos los índices para mayor orden luego de la limpieza
    df['signup_date'] = to_datetime_seriesV2(df['signup_date']) #* Transformamos las fechas a formato datetime
    #df['churn'] = to_bool_series(df['churn']) #? Transformamos los 1/0 a formato booleano.
    return df

# %%
df_clean = clean_clients_df(df) #* Obtenemos el Dataframe ya limpio

# %% [markdown]
# # Verificación de datos faltantes luego de la limpieza

# %%

#* Verificamos que las columnas no posean valores faltantes
mnso.matrix(df_clean)
print("Valores faltantes por columna")
plt.show()

#? Revisamos el nuevo estado del dataframe
revision_rapida(df_clean, 30)

# %%

# ? Eliminación de valores atípicos (IQR) con diagramas de caja antes/después

"""
    >> ¿Qué es un boxplot?

    * Un tipo de diagrama de estadística exploratoria para resumir y
    * visualizar la distribución de los datos numéricos.

    >> Componentes principales
    ? Caja - representa el rango intercuartilico (IQR), es decir, el 50% central de los datos.
    * Linea central (mediana) - Indica el punto medio de los datos (Q2, 50%).
    ? Primer quartil (Q1) - El borde inferior de la caja representa la mediana de la mitad inferior de los datos.
    * Tercer quartil (Q3) - El borde superior de la caja representa la mediana de la mitad superior de los datos.
    ? Bigotes - Indican la viabilidad de los datos, indican los valores máximo y mínimo que no son atípicos.
    ? Todos los valores que estén abajo del mínimo o arriba del máximo se consideran valores atípicos (outliers).
    * Outliers - son puntos individuales que se encuentran muy alejados de la mayoría de los datos, se encuentran
    * por encima o abajo de los bigotes.

    >> ¿Para qué sirve?

    * Comparar la distribución de datos - permite comparar la dispersión y el centro de dos o más conjuntos
    * de datos fácilmente.
    ? Identificar valores atípicos - muestra de forma visual los valores que se consideran inusuales dentro de un
    ? conjunto de datos.
    * Resumir datos - Proporciona un resumen en cinco números (min, Q1, mediana, Q3, max) de manera rápida y clara.
    ? Evaluar la consistencia - una caja más pequeña indica que los valores son bastante similares/cercanos
    ? en relación con la mediana.
"""


def eliminaOutliers(df: pd.DataFrame, cols=None, k: float = 1) -> pd.DataFrame:
    df_copia = df.copy() #* Creamos una copia del dataframe para no afectar al original
    if cols is None: #? Si las columnas no se especifican, se toman las numéricas por defecto
        cols = df_copia.select_dtypes(include="number").columns.tolist() #* Tomamos solo columnas numéricas
    for col in cols: #? Recorremos cada una de las columnas para hacer el cálculo
        q1 = df_copia[col].quantile(0.25) #? Obtenemos el quartil 1 (25% de los datos)
        q3 = df_copia[col].quantile(0.75) #* Obtenemos el quartil 3 (75% de los datos)
        iqr = q3 - q1 #? Calculamos el IQR obteniendo la diferencia entre Q3 y Q1.
        lower = q1 - k * iqr #* Obtenemos el valor mínimo
        upper = q3 + k * iqr #? Obtenemos el valor mínimo
        #* Solo se aceptarán los valores que estén entre el min y el max, eliminando los outliers
        df_copia = df_copia[(df_copia[col] >= lower) & (df_copia[col] <= upper)]
    return df_copia



# %%
"""
    >> Winsorización

    * La winsorización es un procedimiento bastante similar a la eliminación de Outliers, con la diferencia que este
    * remplazarará los valores atípicos (Outilers) con el valor mínimo (outlier debajo del mínimo) o por el valor
    * máximo (outlier arriba del máximo).

"""

# Ejemplo:

def iqr_bounds(s: pd.Series, factor: float = 1.5):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)   #* Calcula Q1 y Q3
    iqr = q3 - q1                                 #? Calcula el rango intercuartílico (IQR)
    return (q1 - factor * iqr, q3 + factor * iqr) #* Devuelve límites inferior y superior


def winsorize_iqr(s: pd.Series, factor: float = 1.5):
    lo, hi = iqr_bounds(s, factor)   #* Calcula los límites con iqr_bounds
    return s.clip(lo, hi), (lo, hi)  #? Recorta valores fuera de los límites

import pandas as pd
s = pd.Series([1, 2, 2, 3, 4, 100])  #! 100 es un outlier
winsor, bounds = winsorize_iqr(s)
print(winsor)

#* Aquí podemos observar que el 100 fue remplazado por un 6.3, el cuál es el valor máximo de los datos que poseemos segun el diagrama boxplot.


# %%
df_clean_sin_outliers = eliminaOutliers(df_clean)

revision_rapida(df_clean_sin_outliers)

# %%

def mostrarDiagramaBoxplot(df: pd.DataFrame):
        #* Obtenemos únicamente los atributos con valores numéricos
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        #* Recorremos cada uno de estos valores.
        for col in num_cols:
                serie = pd.to_numeric(df[col], errors="coerce").dropna() #* Se eliminan los None por si a caso.
                plt.figure(figsize=(6,4))
                plt.boxplot(serie, vert=True, patch_artist=True, boxprops=dict(facecolor="skyblue"))
                plt.title(f"Boxplot de {col}")
                plt.ylabel(col)
                plt.grid(True, linestyle="--", alpha=0.6)
                plt.show()

print("Diagrama ANTES de eliminar outliers")
mostrarDiagramaBoxplot(df_clean)

print("Diagrama DESPUES de eliminar outliers")
mostrarDiagramaBoxplot(df_clean_sin_outliers)




# %%
"""
    * Parcelas de distribución con tendencia central, asimetría, curtosis
    

    * Primero, entendamos los conceptos:

    >> 1. ¿Qué se entiende por Parcelas/Diagramas de distribución?

    * Se refiere a los gráficos que muestran la distribución/dispersión de los datos para comprender
    * la relación entre dos variables numéricas (X, Y).

    >> Conceptos de la distribución

    * Forma simétrica: distribución normal o cercana (datos centralizados o que se encuentran en el área central del gráfico)
    ? Forma sesgada/asimétrica: distribución más cargada hacia un lado (datos agrupados muy a la izquierda o derecha del gráfico)
    * Curtosis/Kurtosis: Representa el tamaño de las colas/rectangulos del gráfico.
    ? KDE: Curvas de densidad (línea que mide la densidad de los datos en el gráfico).

    >> 2. Tendencia central

    * Media aritmética (mean): promedio aritmético de los datos. Representa el conjunto total de datos.
    ? Mediana (median): valor central (50%).
    * Moda (mode): valor más frecuente (puede haber más de uno, empate).

    >> 3. Asimetría (Skewness)
    * Qué tan cargada está la distribución hacia un lado u otro:

    ? Skew = o aproximado a 0   --> Simétrica (datos centralizados o aproximadamente centralizados).
    * Skew > o                  --> sesgo (dirección?) a la derecha (cola o rectangulo largo a la derecha)
    ? Skew < o                  --> sesgo a la izquierda (cola o rectangulo largo a la izquierda)

    >> 4. Curtosis (Kurtosis)
    * Mide la altura y concentración de las colas

    ? Curtosis = 3 aproximado a 3   --> Normal (mesocúrtica) (La forma de la curva es similar a la distribución normal).
    * Curtosis > 3                  --> Colas más picudas (leptocúrtica) -> más concentración en el centro y mayor cantidad de datos alejados de la media (outliers).
    ? Curtosis < 3                  --> Colas más planas (platicúrtica) -> datos menos concentrados en el centro y menos valores atípicos (outliers).

    
    >> ¿Para qué sirve todo esto?

    * Nos permite "Explorar" los datos y ver su comportamiento antes de aplicar modelos.
    ? Nos permite ver la "Calidad de los datos", detectando valores atípicos, sesgos o distribuciones raras.
    * Nos permite "Preparar los datos para modelos", ya que algunos algoritmos (como la regresión líneal) asumen que los datos
    * son normales, por lo tanto se necesita saber si los datos cumplen con los requerimientos del algoritmo a elegir.

    >> Métodos para obtener cada uno de estos datos

    media =     df_clean[col].mean()
    mediana =   df_clean[col].median()
    moda =      df_clean[col].mode().iloc[0] if not serie.mode().empty else np.nan
    asimetria = df_clean[col].skew()        # >0 asimetría derecha, <0 izquierda
    curtosis =  df_clean[col].kurt()        # >3 leptocúrtica, <3 platicúrtica

    >> KDE (Kernel Density Estimation)
    * Es una curva continua que muestra dónde se concentran los datos.
    ? A diferencia de un histograma, que agrupa datos en bloques, KDE coloca una
    ? "función suave (kernel)" (línea) sobre cada punto de datos y la suma para formar una curva.
    * Esta función genera un conjunto de "colinas" que representan los picos o puntos de mayor concentración de datos.

    >> ¿Para qué es útil KDE?
    * Permite detectar modos (picos) en la distribución, incluso si son sutiles.
    ? Es ideal para análisis exploratorio de datos cuando no se conoce la forma de la distribución.
    * Se usan en campos como machine learning, bioestadística, finanzas y ciberseguridad para detectar patrones o anomalías.

    ! KDE solo se puede calcular si hay datos variados.
    *- Si todos los valores son iguales (ej. todos son 5), la KDE intentará colocar una función kernel (como una gaussiana) sobre cada punto.
    ?- Pero como todos los puntos están en el mismo lugar, la suma de esas funciones será una única curva estrecha y artificial, no una distribución real.
    *- El resultado no tiene sentido estadístico: no hay densidad que estimar, solo un valor repetido.


"""

def gráficoDeDistribución(df: pd.DataFrame):
    #* Obtenemos EL NOMBRE DE LAS COLUMNAS con registros numéricos o booleanos
    num_cols = df.select_dtypes(include=["number", "bool"]).columns.tolist()
    
    #? Recorremos el listado de nombres de columnas
    for col in num_cols:
        print(col)

        #* Obtenemos la columna + sus registros (Series)
        serie : pd.Series = df[col].dropna()
        if serie.dtype == "bool": serie = serie.astype(int) #? Si la columna posee booleanos, lo transformamos a numérico (1 y 0).
        else: serie = pd.to_numeric(df[col], errors="coerce").dropna() #* Si no, mantenenmos el contenido en numérico.

        media, mediana, moda, asimetria, curtosis = medidasGráficoDispersión(serie)

        #? Configuración del gráfico
        plt.figure(figsize=(7, 4))
        plt.hist(serie, bins=30, density=True, alpha=0.6, edgecolor="black")
        
        #* Arrojamos un error en caso de que los registros del Series sean muy identicos entre sí.
        #* Así solo mostramos los gráficos que realmente pueden calcular KDE. 
        try:
            serie.plot(kind="kde", linewidth=2)
        except np.linalg.LinAlgError:
            print(f"No se puede calcular KDE para la columna {col} (poca variabilidad).")

        #* Líneas que representan las medidas
        plt.axvline(media, color="red", linestyle="--", linewidth=2, label=f"Media: {media:.2f}")
        plt.axvline(mediana, color="green", linestyle=":", linewidth=2, label=f"Mediana: {mediana:.2f}")
        plt.axvline(moda, color="blue", linestyle="-.", linewidth=2, label=f"Moda: {moda:.2f}")

        plt.title(f"Distribución de {col}")
        plt.xlabel(col)
        plt.ylabel("Densidad")
        plt.grid(True)

        #? Texto con asimetría y curtosis
        plt.text(x=plt.xlim()[0], y=plt.ylim()[1]*0.9, 
                s=f"Asimetría: {asimetria:.2f}\nCurtosis: {curtosis:.2f}", 
                fontsize=10, color="black")


        plt.show()

def medidasGráficoDispersión(s : pd.Series):
    media =     s.mean()
    mediana =   s.median()
    moda =      s.mode().iloc[0] if not s.mode().empty else np.nan
    asimetria = s.skew()        # >0 asimetría derecha, <0 izquierda
    curtosis =  s.kurt()        # >3 leptocúrtica, <3 platicúrtica

    return media, mediana, moda, asimetria, curtosis


# %%

gráficoDeDistribución(df_clean) #* Análisis con outliers

# %%
gráficoDeDistribución(df_clean_sin_outliers) #* Análisis SIN outliers

# %%
"""
    ? Codificación (OrdinalEncoder & OneHotEncoder)
    * Matriz de correlación y variables más correlacionadas
"""

import seaborn as sns

num_df =  df_clean_sin_outliers.select_dtypes(include="number")
corr = num_df.corr()

plt.figure(figsize=(10, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True)
plt.title("Matriz de Correlación")
plt.show()



