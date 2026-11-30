"""Entrena el clasificador de tipo de padecimiento con el Catálogo CIE-10 (datos.gob.mx).

Uso:
    python train_model.py catalogo_cie10.csv

Genera: modelo_cie10.pkl (modelo + metadatos que usa app.py)
"""
import sys
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

RUTA_CSV = sys.argv[1] if len(sys.argv) > 1 else "catalogo_cie10.csv"

CLASES = {
    1: "Enfermedades transmisibles",
    2: "Enfermedades crónico-degenerativas",
    3: "Otras enfermedades",
    4: "Atención a sanos",
}

# ---------- 1. Carga y limpieza ----------
df = pd.read_csv(RUTA_CSV, low_memory=False)

# Variable objetivo: CLAVE_PROGRAMA_SIS (1-4). Las filas sin valor son "No aplica".
df = df[df["CLAVE_PROGRAMA_SIS"].notna()].copy()
df["y"] = df["CLAVE_PROGRAMA_SIS"].astype(int)

# Variable creada a partir de la clave (ej. A00 -> número 0)
df["NUM"] = pd.to_numeric(df["CATALOG_KEY"].str[1:3], errors="coerce")
df = df.dropna(subset=["NUM"])

CATEGORICAS = ["LETRA", "LSEX", "TRIVIAL", "CBD", "AF_PRIN", "EPI_MORBI"]
NUMERICAS = ["NUM"]
X = df[CATEGORICAS + NUMERICAS]
y = df["y"]

# ---------- 2. Entrenamiento ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pre = ColumnTransformer(
    [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAS)],
    remainder="passthrough",
)
modelo = Pipeline([
    ("pre", pre),
    ("rf", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
])
modelo.fit(X_train, y_train)

pred = modelo.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"Filas usadas: {len(df)}")
print(f"Accuracy en prueba: {acc:.2%}")
print(classification_report(y_test, pred, target_names=[CLASES[c] for c in sorted(CLASES)]))
assert acc >= 0.80, "El modelo no alcanza el 80% requerido"

# ---------- 3. Metadatos para la app ----------
# Nombre de cada categoría de 3 caracteres (ej. A00 -> CÓLERA) para dar contexto a Groq
completo = pd.read_csv(RUTA_CSV, low_memory=False, usecols=["CATALOG_KEY", "NOMBRE", "CAPITULO"])
cat3 = completo[completo["CATALOG_KEY"].str.len() == 3]
categorias = {r.CATALOG_KEY: {"nombre": str(r.NOMBRE).strip(), "capitulo": str(r.CAPITULO).strip()}
              for r in cat3.itertuples()}
# Claves sin subcategorías vienen como "I10X": se registran también como "I10"
conx = completo[(completo["CATALOG_KEY"].str.len() == 4) & completo["CATALOG_KEY"].str.endswith("X")]
for r in conx.itertuples():
    categorias.setdefault(r.CATALOG_KEY[:3], {"nombre": str(r.NOMBRE).strip(), "capitulo": str(r.CAPITULO).strip()})

# Valores típicos de cada categoría de 3 caracteres (moda de sus subcategorías),
# para que la app llene sola las opciones al escribir una clave
df["CAT3"] = df["CATALOG_KEY"].str[:3]
valores = (df.groupby("CAT3")[CATEGORICAS]
             .agg(lambda s: s.astype(str).mode().iloc[0])
             .to_dict(orient="index"))

paquete = {
    "modelo": modelo,
    "accuracy": float(acc),
    "n_filas": int(len(df)),
    "clases": CLASES,
    "features": CATEGORICAS + NUMERICAS,
    "opciones": {c: sorted(df[c].astype(str).unique().tolist()) for c in CATEGORICAS},
    "distribucion": df["y"].map(CLASES).value_counts().to_dict(),
    "categorias": categorias,
    "valores": valores,
}
joblib.dump(paquete, "modelo_cie10.pkl", compress=3)
print("Guardado modelo_cie10.pkl")
