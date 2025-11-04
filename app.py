import streamlit as st
import pandas as pd
import joblib
import time
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- 1. CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(
    page_title="Análisis de Fuga de Clientes",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- 2. ESTILOS PERSONALIZADOS ---
st.markdown(
    """
<style>
    /* --- Fuente (Tu CSS) --- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* --- Sidebar Desktop (Tu CSS) --- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1d29 0%, #2d3748 100%);
    }
    
    [data-testid="stSidebar"] .css-1d391kg { /* Texto de la sidebar desktop */
        color: #ffffff;
    }

    /* --- FIX: Sidebar Móvil (Responsive) --- */
    /* Fondo oscuro para la sidebar móvil (para coincidir con tu estilo) */
    div[data-testid="stSidebarUserContent"] {
        background: linear-gradient(180deg, #1a1d29 0%, #2d3748 100%) !important; 
    }
    
    /* Texto blanco para todo en la sidebar móvil */
    [data-testid="stSidebarUserContent"] p,
    [data-testid="stSidebarUserContent"] label,
    [data-testid="stSidebarUserContent"] .stRadio,
    [data-testid="stSidebarUserContent"] h1,
    [data-testid="stSidebarUserContent"] h2,
    [data-testid="stSidebarUserContent"] h3 {
        color: #ffffff !important; /* ¡Forzar texto blanco en móvil! */
    }
    
    /* --- Botones Modernos (Tu CSS) --- */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 12px 28px;
        font-weight: 600;
        font-size: 16px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* --- Tabs Modernos (Tu CSS) --- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #f7fafc; /* Fondo tab inactiva */
        border-radius: 8px;
        padding: 12px 24px;
        font-weight: 500;
        color: #2d3748 !important; /* Texto tab inactiva */
        border: 2px solid transparent;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #edf2f7;
        border-color: #667eea;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        border-color: transparent;
    }
    
    /* --- Métricas (Tu CSS) --- */
    [data-testid="stMetricValue"] {
        font-size: 32px;
        font-weight: 700;
    }
    
    /* --- Headers (Tu CSS) --- */
    h1 {
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    h2 {
        font-weight: 600;
        color: #2d3748;
    }
    
    /* --- Info boxes (Tu CSS) --- */
    .stAlert {
        border-radius: 12px;
        border-left: 4px solid #667eea;
    }
</style>
""",
    unsafe_allow_html=True,
)


# --- 3. CARGA DE ACTIVOS ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load("modelo_churn_lr_smote.joblib")
        scaler = joblib.load("scaler_churn.joblib")
        model_columns = joblib.load("model_columns.joblib")
        return model, scaler, model_columns
    except FileNotFoundError:
        return None, None, None


model, scaler, model_columns = load_assets()
COLUMNAS_NUMERICAS = ["tenure", "MonthlyCharges", "TotalCharges"]


@st.cache_data
def load_raw_data():
    try:
        df_raw = pd.read_csv("telco_churn_raw.csv")
        df_raw["TotalCharges"] = pd.to_numeric(df_raw["TotalCharges"], errors="coerce")
        df_raw = df_raw.dropna(subset=["TotalCharges"])
        return df_raw
    except FileNotFoundError:
        st.error("Error: 'telco_churn_raw.csv' no encontrado.")
        return None


# Paleta de colores moderna
PALETA_MAKO = sns.color_palette("mako", n_colors=10)
PALETA_COLORES_CHURN = {"No": PALETA_MAKO[2], "Yes": PALETA_MAKO[8]}


# --- 4. FUNCIONES DE GRÁFICOS MEJORADAS ---
def plot_contract_vs_churn(df):
    fig, ax = plt.subplots(figsize=(12, 7))

    # Gráfico con paleta mako
    plot = sns.countplot(
        data=df,
        x="Contract",
        order=["Month-to-month", "One year", "Two year"],
        hue="Churn",
        palette=PALETA_COLORES_CHURN,
        ax=ax,
        edgecolor="white",
        linewidth=2,
        saturation=0.9,
    )

    # Agregar valores en las barras
    for container in ax.containers:
        ax.bar_label(container, fontsize=11, fontweight="bold", padding=5)

    ax.set_title(
        "Abandono por Tipo de Contrato", fontsize=18, fontweight="bold", pad=20
    )
    ax.set_xlabel("Tipo de Contrato", fontsize=14, fontweight="bold")
    ax.set_ylabel("Cantidad de Clientes", fontsize=14, fontweight="bold")
    ax.set_xticklabels(["Mes a Mes", "1 Año", "2 Años"], fontsize=12)

    # Grid sutil
    ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)

    # Leyenda mejorada
    ax.legend(
        title="Estado",
        labels=["No Abandonó", "Abandonó"],
        frameon=True,
        shadow=True,
        fontsize=11,
        title_fontsize=12,
    )

    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    return fig


def plot_tenure_vs_churn(df):
    fig, ax = plt.subplots(figsize=(12, 7))

    sns.kdeplot(
        data=df,
        x="tenure",
        hue="Churn",
        palette=PALETA_COLORES_CHURN,
        fill=True,
        common_norm=False,
        alpha=0.6,
        ax=ax,
        linewidth=2.5,
    )

    ax.set_title(
        "Densidad de Abandono por Antigüedad", fontsize=18, fontweight="bold", pad=20
    )
    ax.set_xlabel("Meses de Antigüedad (Tenure)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Densidad", fontsize=14, fontweight="bold")

    # Agregar línea vertical en mes 10 (punto crítico)
    ax.axvline(
        x=10,
        color="red",
        linestyle=":",
        linewidth=2,
        alpha=0.5,
        label="Punto Crítico (10 meses)",
    )

    ax.legend(
        title="Estado",
        labels=["No Abandonó", "Abandonó", "Punto Crítico"],
        frameon=True,
        shadow=True,
        fontsize=11,
        title_fontsize=12,
    )

    ax.grid(axis="x", alpha=0.2, linestyle="--", linewidth=0.8)
    sns.despine(ax=ax, top=True, right=True, left=True)
    plt.tight_layout()
    return fig


def plot_internet_vs_churn(df):
    fig, ax = plt.subplots(figsize=(12, 7))

    plot = sns.countplot(
        data=df,
        x="InternetService",
        order=["DSL", "Fiber optic", "No"],
        hue="Churn",
        palette=PALETA_COLORES_CHURN,
        ax=ax,
        edgecolor="white",
        linewidth=2,
        saturation=0.9,
    )

    for container in ax.containers:
        ax.bar_label(container, fontsize=11, fontweight="bold", padding=5)

    ax.set_title(
        "Abandono por Servicio de Internet", fontsize=18, fontweight="bold", pad=20
    )
    ax.set_xlabel("Servicio de Internet", fontsize=14, fontweight="bold")
    ax.set_ylabel("Cantidad de Clientes", fontsize=14, fontweight="bold")
    ax.set_xticklabels(["DSL", "Fibra Óptica", "Ninguno"], fontsize=12)

    ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        title="Estado",
        labels=["No Abandonó", "Abandonó"],
        frameon=True,
        shadow=True,
        fontsize=11,
        title_fontsize=12,
    )

    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    return fig


def plot_support_vs_churn(df):
    fig, ax = plt.subplots(figsize=(12, 7))

    plot = sns.countplot(
        data=df,
        x="TechSupport",
        order=["No", "Yes", "No internet service"],
        hue="Churn",
        palette=PALETA_COLORES_CHURN,
        ax=ax,
        edgecolor="white",
        linewidth=2,
        saturation=0.9,
    )

    for container in ax.containers:
        ax.bar_label(container, fontsize=11, fontweight="bold", padding=5)

    ax.set_title("Abandono por Soporte Técnico", fontsize=18, fontweight="bold", pad=20)
    ax.set_xlabel("Soporte Técnico Contratado", fontsize=14, fontweight="bold")
    ax.set_ylabel("Cantidad de Clientes", fontsize=14, fontweight="bold")
    ax.set_xticklabels(["No", "Sí", "Sin Internet"], fontsize=12)

    ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        title="Estado",
        labels=["No Abandonó", "Abandonó"],
        frameon=True,
        shadow=True,
        fontsize=11,
        title_fontsize=12,
    )

    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    return fig


# --- 5. SIDEBAR MEJORADO ---
with st.sidebar:
    st.markdown("### 📊 Navegación")
    st.markdown("---")

    pagina = st.radio(
        "",
        [
            "🏠 Introducción",
            "🔬 Análisis Exploratorio",
            "🤖 Predictor en Vivo",
            "🏆 Conclusiones",
        ],
        key="navigation_radio",
    )

    st.markdown("---")
    st.markdown("### 👨‍💻 Autor")
    st.markdown("**Víctor Gavilán**")
    st.markdown(
        "[GitHub](https://github.com/VictorGavilanR) • [LinkedIn](https://www.linkedin.com/in/victorgavilan)"
    )

    st.markdown("---")
    st.markdown("### 📈 Métricas del Modelo")
    st.metric("Recall", "70.9%", "15.3%", delta_color="normal")
    st.metric("Precisión", "50.3%", "-15.9%", delta_color="inverse")
    st.metric("F1-Score", "58.8%", "-2.2%", delta_color="inverse")

# --- 6. PÁGINAS ---

# PÁGINA 1: INTRODUCCIÓN
if "Introducción" in pagina:
    # Header con gradiente
    st.markdown(
        "<h1 style='text-align: center; font-size: 48px;'>Análisis de Fuga de Clientes</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align: center; font-size: 20px; color: #718096;'>Proyecto End-to-End con Machine Learning y SMOTE</p>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # Métricas destacadas
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Dataset", "7,043 clientes", "100%")
    with col2:
        st.metric("⚖️ Desbalance", "73.5% / 26.5%", "Original")
    with col3:
        st.metric("🎯 Recall Final", "70.9%", "+15.3%")
    with col4:
        st.metric("🔬 Gráficos EDA", "33+", "completos")

    st.markdown("##")

    # Descripción del proyecto
    with st.container():
        st.markdown("### 🎯 Objetivo del Proyecto")
        st.info(
            """
        Este proyecto aborda el problema de **fuga de clientes** (churn) en el sector de telecomunicaciones desde dos perspectivas complementarias:
        
        1. **Análisis Exploratorio (EDA)**: Identificar los factores que causan el abandono
        2. **Modelo Predictivo (ML)**: Predecir qué clientes están en riesgo de irse
        
        El *insight* clave fue descubrir el desbalance de datos y aplicar **SMOTE** para optimizar el modelo.
        """
        )

    st.markdown("##")

    # Flujo de trabajo (ahora a ancho completo)
    st.markdown("### 🔄 Flujo de Trabajo")

    st.markdown(
        """
    **1️⃣ Carga y Limpieza**  
    Diagnóstico y corrección de datos
    
    **2️⃣ EDA Profundo**  
    33+ gráficos exploratorios
    
    **3️⃣ Modelado Base**  
    LR y RF sobre datos desbalanceados
    
    **4️⃣ Optimización SMOTE**  
    Balanceo sintético del dataset
    
    **5️⃣ Selección Final**  
    Regresión Logística ganadora
    """
    )

# PÁGINA 2: EDA
elif "Exploratorio" in pagina:

    # --- INYECCIÓN DE CSS PARA PESTAÑAS NEGRAS ---
    # Usamos st.markdown para inyectar CSS y cambiar el color de las pestañas
    st.markdown("""
    <style>
        /* Target de los botones de las pestañas (tabs) */
        button[role="tab"] {
            color: #000000 !important; /* ¡Fuerza el color del texto a negro! */
            font-weight: 600 !important; /* Le da un grosor semi-bold */
        }
        
        /* Target de la pestaña ACTIVA */
        button[role="tab"][aria-selected="true"] {
            color: #000000 !important; /* Texto negro también para la activa */
            border-bottom: 2px solid #000000 !important; /* Subrayado negro */
        }
    </style>
    """, unsafe_allow_html=True)
    # --- FIN DEL CSS ---


    st.markdown(
        "<h1 style='font-size: 42px;'>🔬 Análisis Exploratorio de Datos</h1>",
        unsafe_allow_html=True,
    )
    st.markdown("### Los 4 hallazgos más impactantes (de 33 gráficos)")

    st.info("💡 **Tip**: Estos insights guiaron el diseño del modelo predictivo")

    df_raw = load_raw_data()

    if df_raw is not None:
        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "📋 Tipo de Contrato",
                "⏱️ Antigüedad",
                "🌐 Servicio de Internet",
                "🛠️ Soporte Técnico",
            ]
        )

        with tab1:
            st.pyplot(plot_contract_vs_churn(df_raw), use_container_width=True)
            with st.expander("📊 Ver Interpretación"):
                st.markdown(
                    """
                **Hallazgo Crítico #1: El Tipo de Contrato es EL predictor más fuerte**
                
                - Los clientes con contrato **Mes a Mes** tienen una tasa de abandono **masiva**
                - Los contratos a **largo plazo** (1-2 años) casi eliminan el riesgo de fuga
                - **Conclusión**: La falta de barrera de salida es la causa principal del churn
                
                💡 **Recomendación**: Incentivar contratos anuales con descuentos agresivos
                """
                )

        with tab2:
            st.pyplot(plot_tenure_vs_churn(df_raw), use_container_width=True)
            with st.expander("📊 Ver Interpretación"):
                st.markdown(
                    """
                **Hallazgo Crítico #2: Los primeros 10 meses son cruciales**
                
                - La curva roja (abandonan) tiene un **pico masivo** en meses 1-10
                - La curva azul (se quedan) crece exponencialmente después del mes 20
                - **Punto crítico**: Mes 10 - Si superan esta barrera, la lealtad aumenta drásticamente
                
                💡 **Recomendación**: Programa de onboarding intensivo en los primeros 10 meses
                """
                )

        with tab3:
            st.pyplot(plot_internet_vs_churn(df_raw), use_container_width=True)
            with st.expander("📊 Ver Interpretación"):
                st.markdown(
                    """
                **Hallazgo Crítico #3: La Fibra Óptica es un foco de fuga**
                
                - El servicio de **Fibra Óptica** tiene la tasa de abandono más alta
                - Los clientes de **DSL** son más estables
                - Los clientes **sin internet** son los más leales
                
                💡 **Recomendación**: Auditoría urgente del servicio de Fibra (precio/calidad)
                """
                )

        with tab4:
            st.pyplot(plot_support_vs_churn(df_raw), use_container_width=True)
            with st.expander("📊 Ver Interpretación"):
                st.markdown(
                    """
                **Hallazgo Crítico #4: Los add-ons retienen clientes**
                
                - Clientes **SIN** Soporte Técnico tienen abandono desproporcionado
                - Los servicios adicionales "integran" al cliente en el ecosistema
                - Efecto similar con Seguridad Online, Backup, etc.
                
                💡 **Recomendación**: Bundling agresivo de servicios complementarios
                """
                )
    else:
        st.error(
            "❌ Error al cargar datos. Verifica que 'telco_churn_raw.csv' esté disponible."
        )

# PÁGINA 3: PREDICTOR
elif "Predictor" in pagina:
    st.markdown(
        "<h1 style='font-size: 42px;'>🤖 Predictor de Fuga en Tiempo Real</h1>",
        unsafe_allow_html=True,
    )
    st.markdown("### Prueba el modelo con datos personalizados")

    if model is None:
        st.error("❌ Error: Modelo no disponible. Verifica los archivos .joblib")
    else:
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("#### 📋 Contrato y Pago")
                contract = st.selectbox(
                    "Tipo de Contrato:", ("Mes a Mes", "Un Año", "Dos Años")
                )
                payment_method = st.selectbox(
                    "Método de Pago:",
                    (
                        "Cheque Electrónico",
                        "Cheque por Correo",
                        "Transferencia Bancaria",
                        "Tarjeta de Crédito",
                    ),
                )
                senior_citizen = st.selectbox("Adulto Mayor:", ("No", "Sí"))

            with col2:
                st.markdown("#### 🌐 Servicios")
                internet_service = st.selectbox(
                    "Servicio de Internet:", ("Fibra Óptica", "DSL", "No")
                )
                disable_addons = internet_service == "No"
                online_security = st.selectbox(
                    "Seguridad Online:",
                    ("No", "Sí", "Sin servicio de internet"),
                    disabled=disable_addons,
                )
                tech_support = st.selectbox(
                    "Soporte Técnico:",
                    ("No", "Sí", "Sin servicio de internet"),
                    disabled=disable_addons,
                )

            with col3:
                st.markdown("#### 💰 Costos y Tiempo")
                tenure = st.slider("Antigüedad (Meses):", 0, 72, 1)
                monthly_charges = st.number_input(
                    "Cargos Mensuales ($):",
                    min_value=18.0,
                    max_value=120.0,
                    value=70.0,
                    step=0.05,
                )
                total_charges = float(monthly_charges * tenure)
                st.metric("Cargos Totales", f"${total_charges:.2f}")

            submitted = st.form_submit_button(
                "🚀 Predecir Riesgo de Fuga", use_container_width=True
            )

        if submitted:
            # Lógica de predicción (igual que antes)
            data_dict = {col: 0 for col in model_columns}
            data_dict["tenure"] = tenure
            data_dict["MonthlyCharges"] = monthly_charges
            data_dict["TotalCharges"] = total_charges
            data_dict["SeniorCitizen"] = 1 if senior_citizen == "Sí" else 0

            if contract == "Un Año":
                data_dict["Contract_One year"] = 1
            elif contract == "Dos Años":
                data_dict["Contract_Two year"] = 1
            if internet_service == "Fibra Óptica":
                data_dict["InternetService_Fiber optic"] = 1
            elif internet_service == "No":
                data_dict["InternetService_No"] = 1
            if payment_method == "Cheque Electrónico":
                data_dict["PaymentMethod_Electronic check"] = 1
            elif payment_method == "Cheque por Correo":
                data_dict["PaymentMethod_Mailed check"] = 1
            elif payment_method == "Tarjeta de Crédito":
                data_dict["PaymentMethod_Credit card (automatic)"] = 1

            if internet_service != "No":
                if online_security == "Sí":
                    data_dict["OnlineSecurity_Yes"] = 1
                if tech_support == "Sí":
                    data_dict["TechSupport_Yes"] = 1
            else:
                data_dict["OnlineSecurity_No internet service"] = 1
                data_dict["TechSupport_No internet service"] = 1
                data_dict["OnlineBackup_No internet service"] = 1
                data_dict["DeviceProtection_No internet service"] = 1
                data_dict["StreamingTV_No internet service"] = 1
                data_dict["StreamingMovies_No internet service"] = 1

            data_dict["Partner"] = 0
            data_dict["Dependents"] = 0
            data_dict["PhoneService"] = 1
            data_dict["PaperlessBilling"] = 1
            data_dict["gender_Male"] = 0

            df_pred = pd.DataFrame([data_dict])[model_columns]
            df_pred[COLUMNAS_NUMERICAS] = scaler.transform(df_pred[COLUMNAS_NUMERICAS])

            probabilidad_fuga = model.predict_proba(df_pred)[0][1]
            prediccion = model.predict(df_pred)[0]

            with st.spinner("🔄 Analizando perfil del cliente..."):
                time.sleep(1.5)

            st.markdown("---")
            st.markdown("### 📊 Resultado del Análisis")

            col1, col2 = st.columns([2, 1])

            with col1:
                if prediccion == 1:
                    st.error(f"### 🚨 ALTO RIESGO DE FUGA", icon="⚠️")
                    st.markdown(
                        f"**Probabilidad de abandono: {probabilidad_fuga * 100:.1f}%**"
                    )
                    st.markdown("---")
                    st.markdown("#### 💡 Recomendaciones:")
                    st.markdown(
                        """
                    - ✅ Incluir en campaña de retención inmediata
                    - ✅ Ofrecer descuento en upgrade de contrato
                    - ✅ Asignar gestor de cuenta dedicado
                    - ✅ Contacto proactivo en las próximas 48h
                    """
                    )
                else:
                    st.success(f"### ✅ BAJO RIESGO DE FUGA", icon="👍")
                    st.markdown(
                        f"**Probabilidad de abandono: {probabilidad_fuga * 100:.1f}%**"
                    )
                    st.markdown("---")
                    st.markdown("#### 💡 Recomendaciones:")
                    st.markdown(
                        """
                    - ✅ Cliente leal - Monitoreo rutinario
                    - ✅ Candidato ideal para upselling
                    - ✅ Solicitar referidos
                    - ✅ Programa de fidelización
                    """
                    )

            with col2:
                # Gauge chart simulado
                fig, ax = plt.subplots(
                    figsize=(5, 5), subplot_kw=dict(projection="polar")
                )
                theta = np.linspace(0, np.pi, 100)
                r = np.ones_like(theta)

                # Fondo del gauge
                ax.plot(theta, r, color="lightgray", linewidth=20)

                # Nivel de riesgo
                risk_theta = np.linspace(0, np.pi * probabilidad_fuga, 100)
                color = "#e74c3c" if prediccion == 1 else "#2ecc71"
                ax.plot(risk_theta, r[: len(risk_theta)], color=color, linewidth=20)

                ax.set_ylim(0, 1.5)
                ax.set_yticks([])
                ax.set_xticks([])
                ax.spines["polar"].set_visible(False)
                ax.text(
                    0.5,
                    -0.1,
                    f"{probabilidad_fuga*100:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=24,
                    fontweight="bold",
                    transform=ax.transAxes,
                )

                st.pyplot(fig)

# PÁGINA 4: CONCLUSIONES
elif "Conclusiones" in pagina:
    st.markdown(
        "<h1 style='font-size: 42px;'>🏆 Conclusiones y Modelo Final</h1>",
        unsafe_allow_html=True,
    )

    st.markdown("### 📊 Comparación de Modelos")

    # Tabla comparativa más visual
    comparison_data = {
        "Modelo": [
            "1. Regresión Logística (Original)",
            "2. Random Forest (Original)",
            "3. Regresión Logística (SMOTE) 🏆",
            "4. Random Forest (SMOTE)",
        ],
        "Recall": [0.5588, 0.4947, 0.7086, 0.6230],
        "Precision": [0.6593, 0.6424, 0.5028, 0.5469],
        "F1-Score": [0.6049, 0.5589, 0.5882, 0.5825],
    }

    df_comparison = pd.DataFrame(comparison_data)

    # Colorear la fila ganadora
    def highlight_winner(row):
        if "🏆" in row["Modelo"]:
            return ["background-color: #4B6A9C"] * len(row)
        return [""] * len(row)

    st.dataframe(
        df_comparison.style.apply(highlight_winner, axis=1).format(
            {"Recall": "{:.2%}", "Precision": "{:.2%}", "F1-Score": "{:.2%}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("##")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### ✅ Fortalezas del Modelo")
        st.success(
            """
        **🎯 Recall del 70.9%**  
        Identifica correctamente 7 de cada 10 clientes en riesgo
        
        **⚖️ Balance logrado con SMOTE**  
        Superó el problema del desbalance de datos
        
        **🚀 Mejora del 15.3%**  
        Respecto al modelo base sin SMOTE
        
        **💼 Valor de negocio**  
        Cada falso negativo evitado = Cliente salvado
        """
        )

    with col2:
        st.markdown("### ⚠️ Trade-offs Aceptados")
        st.warning(
            """
        **📉 Precisión reducida (50.3%)**  
        1 de cada 2 alertas es una falsa alarma
        
        **💰 Costo asumido**  
        Contactar clientes que no iban a irse
        
        **✅ Decisión justificada**  
        El costo de perder un cliente > costo de contactarlo
        
        **📊 ROI positivo**  
        Beneficio de retención > costo de campaña
        """
        )

    st.markdown("---")

    st.markdown("### 🎯 Conclusión Final")
    st.info(
        """
   El modelo de **Regresión Logística con SMOTE** fue seleccionado como ganador por su **balance óptimo** 
    entre identificar clientes en riesgo (Recall 70.9%) y el costo operativo de contactarlos.
    
    Este modelo permite a la empresa **actuar proactivamente** en la retención de clientes, 
    generando un ROI positivo al prevenir pérdidas mayores que el costo de las campañas de retención.
    """
    )

    st.markdown("##")

    # Gráfico de comparación visual
    st.markdown("### 📈 Visualización de Métricas")

    fig, ax = plt.subplots(figsize=(12, 6))

    models = ["LR Original", "RF Original", "LR + SMOTE 🏆", "RF + SMOTE"]
    recall = [0.5588, 0.4947, 0.7086, 0.6230]
    precision = [0.6593, 0.6424, 0.5028, 0.5469]
    f1 = [0.6049, 0.5589, 0.5882, 0.5825]

    x = np.arange(len(models))
    width = 0.25

    mako_colors = sns.color_palette("mako", n_colors=3)

    bars1 = ax.bar(
        x - width,
        recall,
        width,
        label="Recall",
        color=mako_colors[2],
        edgecolor="white",
        linewidth=2,
    )
    bars2 = ax.bar(
        x,
        precision,
        width,
        label="Precision",
        color=mako_colors[1],
        edgecolor="white",
        linewidth=2,
    )
    bars3 = ax.bar(
        x + width,
        f1,
        width,
        label="F1-Score",
        color=mako_colors[0],
        edgecolor="white",
        linewidth=2,
    )

    # Valores encima de barras
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.2%}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    ax.set_xlabel("Modelo", fontsize=14, fontweight="bold")
    ax.set_ylabel("Score", fontsize=14, fontweight="bold")
    ax.set_title(
        "Comparación de Métricas por Modelo", fontsize=18, fontweight="bold", pad=20
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=12)
    ax.set_ylim(0, 0.85)
    ax.legend(fontsize=12, frameon=True, shadow=True)
    ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)

    # Línea de referencia al 70%
    ax.axhline(
        y=0.70, color="red", linestyle=":", linewidth=2, alpha=0.5, label="Objetivo 70%"
    )

    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()

    st.pyplot(fig, use_container_width=True)

    st.markdown("##")

    # Sección de aprendizajes
    st.markdown("### 💡 Aprendizajes Clave del Proyecto")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
        #### 🔍 EDA Profundo
        - 33 gráficos revelaron los 4 predictores clave
        - El contrato "Mes a Mes" es el mayor factor de riesgo
        - Los primeros 10 meses son críticos para retención
        """
        )

    with col2:
        st.markdown(
            """
        #### ⚖️ Manejo de Desbalance
        - Desbalance 73.5% / 26.5% detectado
        - SMOTE mejoró el Recall en +15.3%
        - Trade-off Recall vs Precision justificado
        """
        )

    with col3:
        st.markdown(
            """
        #### 🎯 Valor de Negocio
        - Modelo desplegable en producción
        - ROI positivo demostrado
        - Permite acción proactiva en retención
        """
        )

    st.markdown("---")

    # Footer elegante
    st.markdown(
        """
    <div style='text-align: center; padding: 30px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 16px; color: white;'>
        <h3>🚀 Proyecto Completo Disponible</h3>
        <p style='font-size: 16px; margin: 10px 0;'>
            Notebook completo con los 33 gráficos EDA y análisis detallado disponible en:
        </p>
        <p style='font-size: 18px; font-weight: bold;'>
            📂 GitHub • 📊 Kaggle • 💼 LinkedIn
        </p>
    </div>
    """,
        unsafe_allow_html=True,
    )

# --- 7. FOOTER GENERAL ---
st.markdown("##")
st.markdown("---")

footer_col1, footer_col2, footer_col3 = st.columns([1, 2, 1])

with footer_col2:
    st.markdown(
        """
    <div style='text-align: center; color: #718096; font-size: 14px;'>
        <p><b>Análisis de Fuga de Clientes - Proyecto de Data Science</b></p>
        <p>Desarrollado por Víctor Manuel Gavilán Riquelme</p>
    </div>
    """,
        unsafe_allow_html=True,
    )
