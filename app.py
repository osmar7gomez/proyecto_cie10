"""App Streamlit + Groq: clasificador de tipo de padecimiento (Catálogo CIE-10, datos.gob.mx)."""
import os

import altair as alt
import joblib
import pandas as pd
import streamlit as st
from groq import Groq

st.set_page_config(page_title="Clasificador CIE-10", page_icon="🩺", layout="wide")

# Color, ícono y explicación sencilla de cada tipo
TIPOS = {
    "Enfermedades transmisibles": {
        "color": "#ef4444", "icono": "🦠", "corto": "Contagiosa",
        "que_es": "Se puede **contagiar** de una persona a otra.",
        "que_hacer": "Vigilar los casos y, si corresponde, reportarlos a la Secretaría de Salud.",
    },
    "Enfermedades crónico-degenerativas": {
        "color": "#f59e0b", "icono": "⏳", "corto": "Crónica",
        "que_es": "Es de **larga duración**: puede durar años o toda la vida.",
        "que_hacer": "Dar seguimiento y control continuo al paciente.",
    },
    "Otras enfermedades": {
        "color": "#3b82f6", "icono": "🩹", "corto": "Otra",
        "que_es": "**No es contagiosa ni crónica** según el catálogo.",
        "que_hacer": "Atender según el caso, sin vigilancia especial.",
    },
    "Atención a sanos": {
        "color": "#10b981", "icono": "✅", "corto": "Chequeo",
        "que_es": "**No es una enfermedad**: son chequeos o consultas de rutina.",
        "que_hacer": "Usarlo para prevención y control de personas sanas.",
    },
}

st.markdown("""
<style>
.tarjeta {border-radius: 16px; padding: 22px 26px; margin: 6px 0 14px 0;}
.tarjeta h2 {margin: 0; font-size: 1.9rem;}
.tarjeta p {margin: 6px 0 0 0; font-size: 1.05rem;}
.etiqueta {font-size: .85rem; opacity: .8; text-transform: uppercase; letter-spacing: .05em;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def cargar_paquete():
    return joblib.load("modelo_cie10.pkl")


def obtener_cliente():
    try:
        clave = st.secrets["GROQ_API_KEY"]
    except Exception:
        clave = os.getenv("GROQ_API_KEY")
    return Groq(api_key=clave) if clave else None


@st.cache_data(ttl=3600)
def modelo_groq_activo(_cliente):
    """Detecta dinámicamente un modelo de chat activo en la cuenta de Groq."""
    excluir = ("whisper", "guard", "tts", "playai", "orpheus", "distil", "embed")
    ids = [m.id for m in _cliente.models.list().data if getattr(m, "active", True)]
    ids = [i for i in ids if not any(x in i.lower() for x in excluir)]
    for p in ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b"]:
        if p in ids:
            return p
    if not ids:
        raise RuntimeError("No hay modelos de chat activos en Groq")
    return ids[0]


paquete = cargar_paquete()
modelo = paquete["modelo"]
CLASES = paquete["clases"]
opciones = paquete["opciones"]
categorias = paquete["categorias"]

if "historial" not in st.session_state:
    st.session_state.historial = []
if "groq" not in st.session_state:
    st.session_state.groq = {}

# ---------------- Encabezado ----------------
st.title("🩺 Clasificador de padecimientos CIE-10")
st.caption("Herramienta para clínicas y hospitales · Datos: Catálogo CIE-10 de la Secretaría de Salud "
           "(datos.gob.mx, categoría *Catálogo de datos*)")

with st.expander("❓ ¿Cómo se usa?", expanded=False):
    st.markdown(
        "1. **Busca la enfermedad** a la izquierda: escribe la clave (ej. `E11`) o el nombre (ej. `diabetes`).\n"
        "2. Los datos del catálogo **se llenan solos**. Puedes cambiarlos si quieres probar.\n"
        "3. Mira el **resultado**: el tipo de padecimiento y qué tan seguro está el modelo.\n"
        "4. Pulsa **Generar descripción y recomendaciones** para que la IA explique la enfermedad y dé consejos."
    )

# ---------------- Entradas (barra lateral) ----------------
st.sidebar.header("🔎 1. Busca la enfermedad")
claves = sorted(paquete["valores"].keys())
etiquetas = {k: f"{k} — {categorias[k]['nombre'].capitalize()}" if k in categorias else k for k in claves}
clave = st.sidebar.selectbox(
    "Escribe la clave o el nombre",
    claves,
    index=claves.index("A00") if "A00" in claves else 0,
    format_func=lambda k: etiquetas[k],
)
letra, num = clave[0], int(clave[1:3])
info = categorias.get(clave)
nombre = info["nombre"].capitalize() if info else f"Clave {clave}"
base = paquete["valores"].get(clave, {})

st.sidebar.header("📋 2. Datos de entrada")
st.sidebar.caption("✅ Se llenaron solos con el catálogo. Puedes cambiarlos para probar.")


def selector(col, etiqueta, ayuda=None):
    lista = opciones[col]
    valor = base.get(col, "NO")
    idx = lista.index(valor) if valor in lista else 0
    # la key incluye la clave para que se vuelvan a llenar al cambiar de enfermedad
    return st.sidebar.selectbox(etiqueta, lista, index=idx, key=f"{col}_{clave}", help=ayuda)


lsex = selector("LSEX", "Restricción por sexo", "NO = le puede dar a hombres y mujeres")
trivial = selector("TRIVIAL", "¿Afección leve (poco probable de causar muerte)?")
cbd = selector("CBD", "¿Válida como causa de defunción?")
af_prin = selector("AF_PRIN", "¿Válida como diagnóstico principal en hospital?")
epi = selector("EPI_MORBI", "¿Se vigila epidemiológicamente?")

entrada = pd.DataFrame([{
    "LETRA": letra, "LSEX": lsex, "TRIVIAL": trivial, "CBD": cbd,
    "AF_PRIN": af_prin, "EPI_MORBI": epi, "NUM": num,
}])[paquete["features"]]

# ---------------- Validación de los datos ----------------
SEXO_TEXTO = {"NO": "hombres y mujeres", "HOMBRE": "solo hombres", "MUJER": "solo mujeres"}
sexo_catalogo = base.get("LSEX", "NO")
if sexo_catalogo in ("HOMBRE", "MUJER") and lsex != sexo_catalogo:
    st.subheader("📊 3. Resultado")
    st.error(
        f"❌ **No aplica.** Según el catálogo oficial, **{nombre}** ({clave}) solo se presenta en "
        f"**{SEXO_TEXTO[sexo_catalogo].replace('solo ', '')}**, así que no puede registrarse para "
        f"**{SEXO_TEXTO.get(lsex, lsex)}**.\n\n"
        f"Cambia la *Restricción por sexo* a **{sexo_catalogo}** para ver el resultado."
    )
    st.stop()

nombres_cols = {"LSEX": "Restricción por sexo", "TRIVIAL": "Afección leve", "CBD": "Causa de defunción",
                "AF_PRIN": "Diagnóstico principal", "EPI_MORBI": "Vigilancia epidemiológica"}
elegidos = {"LSEX": lsex, "TRIVIAL": trivial, "CBD": cbd, "AF_PRIN": af_prin, "EPI_MORBI": epi}
cambiados = [nombres_cols[c] for c, v in elegidos.items() if base and v != base.get(c)]
if cambiados:
    st.warning(
        "⚠️ Cambiaste datos que no coinciden con el catálogo: **" + ", ".join(cambiados) +
        "**. El resultado puede no ser confiable."
    )

# ---------------- Predicción ----------------
probas = modelo.predict_proba(entrada)[0]
clases_modelo = list(modelo.classes_)
idx = int(probas.argmax())
pred = CLASES[int(clases_modelo[idx])]
confianza = float(probas[idx])
t = TIPOS[pred]

if confianza >= 0.80:
    nivel, texto_nivel = "Alta", "El modelo está muy seguro del resultado."
elif confianza >= 0.60:
    nivel, texto_nivel = "Media", "El modelo está bastante seguro, pero conviene revisarlo."
else:
    nivel, texto_nivel = "Baja", "El modelo tiene dudas: revisa que los datos de la izquierda sean correctos."

# Historial de consultas (sin repetir la misma clave seguida)
registro = {"Clave": clave, "Enfermedad": nombre, "Tipo": t["corto"], "Confianza": f"{confianza:.0%}"}
if not st.session_state.historial or st.session_state.historial[-1] != registro:
    st.session_state.historial.append(registro)

# ---------------- Resultado ----------------
st.subheader("📊 3. Resultado")
col_izq, col_der = st.columns([3, 2], gap="large")

with col_izq:
    st.markdown(f"""
    <div class="tarjeta" style="background:{t['color']}22; border:2px solid {t['color']};">
        <div class="etiqueta">{clave} · {info['capitulo'].capitalize() if info else ''}</div>
        <h2>{nombre}</h2>
        <p style="color:{t['color']}; font-size:1.4rem; font-weight:700;">{t['icono']} {pred}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"**Confianza: {nivel} ({confianza:.0%})** — {texto_nivel}")
    st.progress(confianza)

with col_der:
    st.markdown("**¿Qué significa?**")
    st.markdown(f"{t['icono']} {t['que_es']}")
    st.markdown("**¿Qué debe hacer la clínica?**")
    st.markdown(f"👉 {t['que_hacer']}")

# Gráfica horizontal con colores por tipo y nombres completos
df_prob = pd.DataFrame({
    "Tipo": [CLASES[int(c)] for c in clases_modelo],
    "Probabilidad": probas,
})
grafica = (
    alt.Chart(df_prob)
    .mark_bar(cornerRadiusEnd=6)
    .encode(
        x=alt.X("Probabilidad:Q", axis=alt.Axis(format="%", title=None), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Tipo:N", sort="-x", title=None),
        color=alt.Color("Tipo:N", legend=None,
                        scale=alt.Scale(domain=list(TIPOS), range=[v["color"] for v in TIPOS.values()])),
        tooltip=["Tipo", alt.Tooltip("Probabilidad:Q", format=".1%")],
    )
)
etiquetas_barras = grafica.mark_text(align="left", dx=6).encode(text=alt.Text("Probabilidad:Q", format=".0%"))
st.markdown("**¿Qué tan probable es cada tipo?** (la barra más larga es el resultado)")
st.altair_chart((grafica + etiquetas_barras).properties(height=200), use_container_width=True)

# ---------------- Recomendaciones con Groq ----------------
st.divider()
st.subheader("🤖 4. Descripción y recomendaciones (IA de Groq)")

if st.button("✨ Generar descripción y recomendaciones", type="primary"):
    cliente = obtener_cliente()
    if cliente is None:
        st.error("Falta GROQ_API_KEY en st.secrets.")
    else:
        prompt = (
            "Eres un asesor en salud pública para clínicas y hospitales de México. Un modelo de machine "
            f"learning entrenado con el Catálogo CIE-10 de datos.gob.mx clasificó el padecimiento "
            f"{clave} - {nombre} como '{pred}' con {confianza:.0%} de probabilidad.\n"
            "Responde en español, claro y sencillo para personas sin formación médica "
            "(máximo 250 palabras), con estos títulos en negritas:\n"
            "**📖 ¿Qué es esta enfermedad?** (2 o 3 oraciones: qué es, causas y síntomas principales), "
            "**🏥 Qué debe hacer la clínica**, **🛡️ Prevención para la comunidad**, "
            "**🤝 Impacto social**. En las tres últimas usa viñetas cortas. Termina con una línea "
            "aclarando que es orientación general y no sustituye la valoración médica."
        )
        try:
            with st.spinner("La IA está escribiendo las recomendaciones..."):
                nombre_modelo = modelo_groq_activo(cliente)
                resp = cliente.chat.completions.create(
                    model=nombre_modelo,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.4,
                    max_tokens=800,
                )
            st.session_state.groq[clave] = (resp.choices[0].message.content, nombre_modelo)
        except Exception as e:
            st.error(f"No se pudo consultar Groq: {e}")

if clave in st.session_state.groq:
    texto, nombre_modelo = st.session_state.groq[clave]
    with st.container(border=True):
        st.markdown(texto)
    st.caption(f"Generado con el modelo de Groq `{nombre_modelo}`")
else:
    st.caption("Pulsa el botón para obtener la descripción y recomendaciones de esta enfermedad.")

# ---------------- Historial ----------------
st.divider()
st.subheader("🗂️ Consultas de esta sesión")
hist = pd.DataFrame(st.session_state.historial[::-1])
st.dataframe(hist, use_container_width=True, hide_index=True)
c1, c2 = st.columns([1, 4])
c1.download_button("⬇️ Descargar CSV", hist.to_csv(index=False).encode("utf-8-sig"),
                   "consultas_cie10.csv", "text/csv")
if c2.button("🗑️ Borrar historial"):
    st.session_state.historial = []
    st.rerun()
