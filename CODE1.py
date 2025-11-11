import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(page_title="TOPSIS avec Entropie", layout="wide", page_icon="📊")

st.title("🎯 Méthode TOPSIS avec Entropie et Poids Hiérarchiques")
st.markdown("---")

if 'decision_matrix' not in st.session_state:
    st.session_state.decision_matrix = None
if 'main_criteria' not in st.session_state:
    st.session_state.main_criteria = []

with st.sidebar:
    st.header("⚙ Configuration")
    num_alternatives = st.number_input("Nombre d'alternatives", min_value=2, max_value=20, value=4)
    num_main_criteria = st.number_input("Nombre de critères principaux", min_value=1, max_value=10, value=3)
    st.markdown("---")
    st.info("📚 *Méthode TOPSIS*\nCombine les poids d'entropie (objectifs) et subjectifs pour un classement optimal.")

# --- Fonctions ---
def calculate_entropy_weights(matrix):
    m, n = matrix.shape
    k = 1 / np.log(m)
    # Normalisation
    norm_matrix = matrix / matrix.sum(axis=0)
    P = np.clip(norm_matrix, 1e-10, None)
    e = -k * np.sum(P * np.log(P), axis=0)
    w_entropy = (1 - e) / (1 - e).sum()
    return w_entropy, e

def combine_weights(w_entropy, w_subjective):
    w_combined = (w_entropy * w_subjective)
    return w_combined / w_combined.sum()

def topsis_analysis(matrix, weights, criteria_types):
    m, n = matrix.shape
    # Normalisation TOPSIS standard
    norm_matrix = matrix / np.sqrt((matrix**2).sum(axis=0))
    weighted_matrix = norm_matrix * weights
    # Solutions idéales
    A_plus = np.array([weighted_matrix[:, j].max() if t=='benefit' else weighted_matrix[:, j].min() 
                       for j, t in enumerate(criteria_types)])
    A_minus = np.array([weighted_matrix[:, j].min() if t=='benefit' else weighted_matrix[:, j].max() 
                        for j, t in enumerate(criteria_types)])
    # Distances
    S_plus = np.sqrt(((weighted_matrix - A_plus)**2).sum(axis=1))
    S_minus = np.sqrt(((weighted_matrix - A_minus)**2).sum(axis=1))
    # Score TOPSIS
    C = S_minus / (S_plus + S_minus)
    ranking = np.argsort(-C) + 1
    return {
        'normalized_matrix': norm_matrix,
        'weighted_matrix': weighted_matrix,
        'A_plus': A_plus,
        'A_minus': A_minus,
        'S_plus': S_plus,
        'S_minus': S_minus,
        'proximity': C,
        'ranking': ranking
    }

# --- Onglets ---
tab1, tab2, tab3, tab4 = st.tabs(["📝 Critères", "📊 Matrice de Décision", "🧮 Calculs", "📈 Résultats"])

with tab1:
    st.header("Définition des Critères Principaux et Sous-critères")
    main_criteria_data = []
    for i in range(num_main_criteria):
        st.subheader(f"🔹 Critère Principal {i+1}")
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            main_name = st.text_input(f"Nom", value=f"Critère Principal {i+1}", key=f"main_{i}")
        with col2:
            main_weight = st.number_input(f"Poids subjectif", min_value=0.0, max_value=1.0, value=round(1/num_main_criteria, 3), step=0.01, key=f"weight_{i}")
        with col3:
            num_sub = st.number_input(f"Nb sous-critères", min_value=1, max_value=10, value=2, key=f"numsub_{i}")
        sub_criteria = []
        for j in range(num_sub):
            col_a, col_b = st.columns([3,1])
            with col_a:
                sub_name = st.text_input(f"  └─ Sous-critère {i+1}.{j+1}", value=f"Sous-critère {i+1}.{j+1}", key=f"sub_{i}_{j}")
            with col_b:
                sub_type = st.selectbox(f"Type", ["benefit", "cost"], key=f"type_{i}_{j}")
            sub_criteria.append({'name': sub_name, 'type': sub_type})
        main_criteria_data.append({'name': main_name, 'weight': main_weight, 'sub_criteria': sub_criteria})
        st.markdown("---")
    st.session_state.main_criteria = main_criteria_data
    total_weight = sum([mc['weight'] for mc in main_criteria_data])
    if abs(total_weight - 1.0) > 0.01:
        st.warning(f"⚠ La somme des poids subjectifs est {total_weight:.3f}. Elle devrait être 1.0")
    else:
        st.success(f"✅ Somme des poids subjectifs = {total_weight:.3f}")

with tab2:
    st.header("Matrice de Décision")
    if st.session_state.main_criteria:
        all_sub_criteria = []
        criteria_types = []
        main_criteria_indices = []
        for mc_idx, mc in enumerate(st.session_state.main_criteria):
            for sc in mc['sub_criteria']:
                all_sub_criteria.append(f"{mc['name']}: {sc['name']}")
                criteria_types.append(sc['type'])
                main_criteria_indices.append(mc_idx)
        num_sub_criteria = len(all_sub_criteria)
        if st.session_state.decision_matrix is None or st.session_state.decision_matrix.shape != (num_alternatives, num_sub_criteria):
            st.session_state.decision_matrix = pd.DataFrame(
                data=np.random.uniform(1,10,size=(num_alternatives, num_sub_criteria)),
                columns=all_sub_criteria,
                index=[f"Alternative {i+1}" for i in range(num_alternatives)]
            )
        st.markdown("### 📝 Saisir les valeurs de performance")
        edited_df = st.data_editor(st.session_state.decision_matrix, use_container_width=True, num_rows="fixed")
        st.session_state.decision_matrix = edited_df

with tab3:
    st.header("Calculs Détaillés")
    if st.session_state.decision_matrix is not None and st.button("🚀 Lancer les calculs"):
        matrix = st.session_state.decision_matrix.values
        w_entropy, entropy_values = calculate_entropy_weights(matrix)
        w_subjective = []
        for mc in st.session_state.main_criteria:
            num_sub = len(mc['sub_criteria'])
            for _ in range(num_sub):
                w_subjective.append(mc['weight']/num_sub)
        w_subjective = np.array(w_subjective) / np.sum(w_subjective)
        w_combined = combine_weights(w_entropy, w_subjective)
        criteria_types = [sc['type'] for mc in st.session_state.main_criteria for sc in mc['sub_criteria']]
        results = topsis_analysis(matrix, w_combined, criteria_types)
        st.session_state.results = {'w_entropy': w_entropy, 'w_subjective': w_subjective, 'w_combined': w_combined, 'topsis': results}
        st.success("✅ Calculs terminés avec succès!")

with tab4:
    st.header("Résultats Finaux")
    if 'results' in st.session_state and st.session_state.results is not None:
        topsis = st.session_state.results['topsis']
        ranking_df = pd.DataFrame({
            'Alternative': st.session_state.decision_matrix.index,
            'Proximité Relative (Ci)': topsis['proximity'],
            'Rang': topsis['ranking']
        }).sort_values('Rang')
        st.dataframe(ranking_df.style.format({'Proximité Relative (Ci)': '{:.4f}'}).background_gradient(subset=['Proximité Relative (Ci)'], cmap='RdYlGn'), use_container_width=True)
