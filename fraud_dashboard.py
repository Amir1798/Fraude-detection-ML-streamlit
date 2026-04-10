import streamlit as st
import pandas as pd
import joblib

# Configuration page
st.set_page_config(page_title="Fraud Detection", page_icon="💳", layout="wide")

# Charger modèle
model = joblib.load('random_forest_fraud_model.pkl')

# Titre principal
st.title("💳 Détection de Fraude Bancaire")
st.markdown("### 🔍 Prédiction en temps réel avec Machine Learning")

st.divider()

# Layout en colonnes
col1, col2 = st.columns(2)

# Inputs utilisateur
with col1:
    st.subheader("📝 Entrer les features")

    feature_inputs = {}
    for i in range(15):
        feature_inputs[f'V{i + 1}'] = st.number_input(f'V{i + 1}', value=0.0)

with col2:
    st.subheader("📝 Suite des features")

    for i in range(15, 30):
        feature_inputs[f'V{i + 1}'] = st.number_input(f'V{i + 1}', value=0.0)

st.divider()

# Bouton prédiction centré
if st.button("🚀 Prédire", use_container_width=True):
    input_df = pd.DataFrame([feature_inputs])

    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]

    st.subheader("📊 Résultat")

    if prediction == 1:
        st.error(f"⚠️ Fraude détectée !\n\nProbabilité : {proba:.2%}")
    else:
        st.success(f"✅ Transaction normale\n\nProbabilité de fraude : {proba:.2%}")

    st.progress(float(proba))

st.divider()

# Feature importance
st.subheader("📈 Importance des features")

feature_importances = pd.DataFrame({
    'feature': [f'V{i + 1}' for i in range(30)],
    'importance': model.feature_importances_
}).sort_values(by='importance', ascending=False)

st.bar_chart(feature_importances.head(10).set_index('feature'))

st.divider()
st.subheader("📁 Tester avec un fichier CSV")

uploaded_file = st.file_uploader("Uploader un fichier CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df_uploaded = pd.read_csv(uploaded_file)

        st.write("🔍 Aperçu des données")
        st.dataframe(df_uploaded.head())

        # Vérifier colonnes attendues
        expected_cols = [f'V{i + 1}' for i in range(30)]

        if not all(col in df_uploaded.columns for col in expected_cols):
            st.error("❌ Le fichier doit contenir les colonnes V1 à V30")
        else:
            # Prédictions
            predictions = model.predict(df_uploaded[expected_cols])
            probabilities = model.predict_proba(df_uploaded[expected_cols])[:, 1]

            df_uploaded['Prediction'] = predictions
            df_uploaded['Fraud_Probability'] = probabilities

            st.subheader("📊 Résultats")
            st.dataframe(df_uploaded.head())

            # Statistiques
            fraud_count = df_uploaded['Prediction'].sum()
            total = len(df_uploaded)

            col1, col2 = st.columns(2)
            col1.metric("🔴 Fraudes détectées", int(fraud_count))
            col2.metric("🟢 Transactions normales", int(total - fraud_count))

            # Graphique
            st.subheader("📈 Distribution des prédictions")
            st.bar_chart(df_uploaded['Prediction'].value_counts())

    except Exception as e:
        st.error(f"Erreur lors du traitement du fichier : {e}")