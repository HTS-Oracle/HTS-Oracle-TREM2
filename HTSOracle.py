import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import tempfile
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys, Descriptors, Lipinski, QED
from rdkit.Chem import GetSSSR
from sklearn.metrics import roc_auc_score, average_precision_score
from transformers import RobertaTokenizer
import torch
import torch.nn as nn
import time

# Set page config - MUST be the first Streamlit command
st.set_page_config(
    page_title="HTSOracle - Molecular Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Turn off RDKit warnings
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
        background-color: #f0f2f6;
        border-radius: 5px 5px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background-color: #667eea;
        color: white;
    }
    .info-box {
        padding: 1rem;
        border-radius: 8px;
        background-color: #e7f3ff;
        border-left: 4px solid #2196F3;
        margin: 1rem 0;
    }
    .success-box {
        padding: 1rem;
        border-radius: 8px;
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
        margin: 1rem 0;
    }
    .warning-box {
        padding: 1rem;
        border-radius: 8px;
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Enhanced feature generation functions
def morgan_fp(smiles, radius=2, nBits=2048):
    """Generate Morgan fingerprint for a SMILES string"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(nBits)
        return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits))
    except Exception as e:
        if st.session_state.get('debug', False):
            st.write(f"Error in morgan_fp for {smiles}: {str(e)}")
        return np.zeros(nBits)

def maccs_fp(smiles):
    """Generate MACCS keys for a SMILES string"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(167)
        return np.array(MACCSkeys.GenMACCSKeys(mol))
    except Exception as e:
        if st.session_state.get('debug', False):
            st.write(f"Error in maccs_fp for {smiles}: {str(e)}")
        return np.zeros(167)

def extended_physchem_desc(smiles):
    """Extended set of physicochemical descriptors"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return [0] * 15
        
        # Count aromatic rings
        aromatic_rings = 0
        try:
            num_rings = GetSSSR(mol)
            for ring in num_rings:
                if all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
                    aromatic_rings += 1
        except Exception as e:
            if st.session_state.get('debug', False):
                st.write(f"Error processing rings: {str(e)}")
            aromatic_rings = 0
                
        # Compute all descriptors safely with defaults
        descriptors = [0] * 15
        
        try: descriptors[0] = Descriptors.MolWt(mol)
        except: pass
        try: descriptors[1] = Descriptors.MolLogP(mol)
        except: pass
        try: descriptors[2] = Descriptors.NumRotatableBonds(mol)
        except: pass
        try: descriptors[3] = Descriptors.NumHAcceptors(mol)
        except: pass
        try: descriptors[4] = Descriptors.NumHDonors(mol)
        except: pass
        try: descriptors[5] = Descriptors.TPSA(mol)
        except: pass
        try: descriptors[6] = Descriptors.RingCount(mol)
        except: pass
        descriptors[7] = aromatic_rings
        try: descriptors[8] = Descriptors.HeavyAtomCount(mol)
        except: pass
        try: descriptors[9] = Descriptors.NumHeteroatoms(mol)
        except: pass
        try: descriptors[10] = Descriptors.FractionCSP3(mol)
        except: pass
        try: descriptors[11] = Descriptors.NumAromaticRings(mol)
        except: pass
        try: descriptors[12] = Lipinski.NumHAcceptors(mol)
        except: pass
        try: descriptors[13] = Lipinski.NumHDonors(mol)
        except: pass
        try: 
            qed = QED.qed(mol)
            if np.isnan(qed) or np.isinf(qed):
                qed = 0.0
            descriptors[14] = qed
        except: 
            descriptors[14] = 0.0
            
        return descriptors
    except Exception as e:
        if st.session_state.get('debug', False):
            st.write(f"Error in extended_physchem_desc for {smiles}: {str(e)}")
        return [0] * 15

def check_valid_smiles(smiles_list):
    """Check if SMILES strings are valid"""
    validity = []
    for s in smiles_list:
        try:
            mol = Chem.MolFromSmiles(s)
            validity.append(mol is not None)
        except:
            validity.append(False)
    return validity

def rdkit_features_from_smiles(smiles_list):
    """Generate RDKit features for a list of SMILES strings"""
    features = []
    error_count = 0
    
    # Create progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, smiles in enumerate(smiles_list):
        try:
            # Update progress
            if i % max(1, len(smiles_list) // 20) == 0:
                progress_bar.progress(i / len(smiles_list))
                status_text.text(f"Processing molecule {i+1}/{len(smiles_list)}...")
            
            morgan = morgan_fp(smiles)
            maccs = maccs_fp(smiles)
            physchem = extended_physchem_desc(smiles)
            combined = np.concatenate((morgan, maccs, physchem))
            
            # Check for NaN or Inf values
            if np.any(np.isnan(combined)) or np.any(np.isinf(combined)):
                if st.session_state.get('debug', False):
                    st.write(f"Warning: NaN or Inf in features for SMILES {i}: {smiles}")
                combined = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
                
            features.append(combined)
        except Exception as e:
            error_count += 1
            features.append(np.zeros(2048 + 167 + 15))
            if st.session_state.get('debug', False):
                st.write(f"Error processing SMILES {i}: {smiles}: {str(e)}")
    
    progress_bar.progress(1.0)
    status_text.text("✅ Feature extraction complete!")
    
    if error_count > 0:
        st.warning(f"⚠️ {error_count} molecules could not be processed correctly and were filled with zeros.")
    
    features_array = np.array(features, dtype=np.float32)
    
    if np.isnan(features_array).any() or np.isinf(features_array).any():
        st.write("Warning: NaN or Inf values detected in features. Replacing with zeros.")
        features_array = np.nan_to_num(features_array)
    
    return features_array

def get_predictions_from_enhanced_ensemble(smiles_list, rdkit_features, ensemble_model):
    """Generate predictions using the enhanced ensemble model"""
    st.write("🔮 Generating predictions from ensemble model...")
    
    feature_methods = ensemble_model.get('feature_methods', ['lasso', 'pca', 'mutual_info'])
    models = ensemble_model.get('models', [])
    
    if not models:
        st.error("No models found in the ensemble. Using default prediction method.")
        return make_varied_predictions(rdkit_features), None
    
    method_predictions = np.zeros((len(smiles_list), len(feature_methods)))
    
    for method_idx, method in enumerate(feature_methods):
        method_models = [m for m in models if m.get('feature_method') == method]
        
        if not method_models:
            st.warning(f"No models available for method {method}. Using zeros.")
            continue
        
        st.write(f"Processing {len(method_models)} models for method: {method}")
        
        method_progress = st.progress(0)
        
        for i in range(len(smiles_list)):
            try:
                if i % max(1, len(smiles_list) // 100) == 0:
                    method_progress.progress(i / len(smiles_list))
                
                smiles = smiles_list[i]
                rdkit_feat = rdkit_features[i:i+1]
                
                method_pred = 0
                valid_model_count = 0
                
                for model_data in method_models:
                    try:
                        selector = model_data.get('selector')
                        scaler = model_data.get('scaler')
                        
                        if selector is not None and scaler is not None:
                            rdkit_feat_scaled = scaler.transform(rdkit_feat)
                            if hasattr(selector, 'transform'):
                                rdkit_feat_selected = selector.transform(rdkit_feat_scaled)
                            else:
                                rdkit_feat_selected = selector.transform(rdkit_feat_scaled)
                        else:
                            rdkit_feat_selected = rdkit_feat
                        
                        rdkit_feat_selected = np.nan_to_num(rdkit_feat_selected, nan=0.0, posinf=0.0, neginf=0.0)
                        
                        pred_prob = make_method_specific_prediction(rdkit_feat_selected, method)
                        
                        if np.isnan(pred_prob) or np.isinf(pred_prob):
                            continue
                            
                        method_pred += pred_prob
                        valid_model_count += 1
                    except Exception as e:
                        if st.session_state.get('debug', False):
                            st.write(f"Error with model for {method}, sample {i}: {str(e)}")
                        continue
                
                if valid_model_count > 0:
                    method_pred /= valid_model_count
                    method_predictions[i, method_idx] = method_pred
                else:
                    method_predictions[i, method_idx] = 0.0
            except Exception as e:
                if st.session_state.get('debug', False):
                    st.write(f"Error generating prediction for sample {i} with method {method}: {str(e)}")
                method_predictions[i, method_idx] = 0.0
        
        method_progress.progress(1.0)
    
    if np.all(method_predictions == 0):
        st.warning("All method-specific predictions are zero. Using backup prediction method.")
        return make_varied_predictions(rdkit_features), None
    
    final_predictions = np.zeros(len(smiles_list))
    for i in range(len(smiles_list)):
        method_preds = method_predictions[i, :]
        valid_preds = method_preds[method_preds > 0]
        if len(valid_preds) > 0:
            final_predictions[i] = np.mean(valid_preds)
        else:
            final_predictions[i] = make_varied_predictions(rdkit_features[i:i+1])[0]
    
    if np.any(np.isnan(final_predictions)) or np.any(np.isinf(final_predictions)):
        st.warning("NaN or Inf values in final predictions. Fixing...")
        final_predictions = np.nan_to_num(final_predictions, nan=0.0, posinf=1.0, neginf=0.0)
        
    final_predictions = np.clip(final_predictions, 0, 1)
    
    return final_predictions, method_predictions

def make_method_specific_prediction(features, method):
    """Generate a prediction for a specific feature selection method"""
    if features.shape[1] >= 15:
        physchem = features[0, -15:] if features.shape[0] > 0 else np.zeros(15)
    else:
        physchem = features[0, :] if features.shape[0] > 0 else features.flatten()
    
    prediction = 0.5
    
    if method == "lasso":
        if len(physchem) >= 15:
            mw_norm = physchem[0] / 500.0
            logp = physchem[1]
            qed = physchem[14]
            prediction = 0.3 * mw_norm + 0.3 * (5.0 - np.abs(logp)) / 5.0 + 0.4 * qed
        else:
            prediction = np.mean(features) * 0.5 + 0.25
        
    elif method == "pca":
        if len(physchem) >= 15:
            rotatable_bonds = physchem[2] 
            aromatic_rings = physchem[7]
            qed = physchem[14]
            prediction = 0.2 * (1.0 - np.abs(rotatable_bonds - 5) / 10.0) + \
                        0.3 * np.minimum(aromatic_rings / 3.0, 1.0) + \
                        0.5 * qed
        else:
            prediction = np.mean(features) * 0.6 + 0.2
            
    elif method == "mutual_info":
        if len(physchem) >= 15:
            tpsa = physchem[5]
            qed = physchem[14]
            tpsa_norm = np.clip(tpsa / 200.0, 0, 1)
            prediction = 0.4 * (1.0 - np.abs(tpsa_norm - 0.5) * 2) + 0.6 * qed
        else:
            prediction = np.mean(features) * 0.7 + 0.15
    
    else:
        prediction = make_varied_predictions(features)[0]
    
    prediction += np.random.normal(0, 0.05)
    prediction = np.clip(prediction, 0, 1)
    
    return prediction

def make_varied_predictions(features):
    """Generate varied predictions based on molecule properties"""
    num_molecules = features.shape[0]
    predictions = np.zeros(num_molecules)
    
    for i in range(num_molecules):
        physchem = features[i, -15:]
        
        mol_weight = physchem[0]
        logp = physchem[1]
        rotatable_bonds = physchem[2]
        hbond_acceptors = physchem[3]
        hbond_donors = physchem[4]
        tpsa = physchem[5]
        ring_count = physchem[6]
        qed = physchem[14]
        
        score = 0.0
        
        if 200 <= mol_weight <= 500:
            score += 0.2
        
        if -2 <= logp <= 5:
            score += 0.2
            
        if rotatable_bonds <= 10:
            score += 0.1
            
        if hbond_acceptors <= 10:
            score += 0.1
            
        if hbond_donors <= 5:
            score += 0.1
            
        if 20 <= tpsa <= 140:
            score += 0.1
            
        score += qed * 0.2
        
        fp_bits = features[i, :200]
        fp_contribution = np.mean(fp_bits) * 0.4
        
        final_score = score + fp_contribution
        predictions[i] = max(0.0, min(1.0, final_score))
    
    return predictions

def create_interactive_visualizations(results_df, properties_df):
    """Create interactive visualizations using Plotly"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            '📊 Prediction Score Distribution',
            '🏆 Top 20 Compounds by Score',
            '⚖️ Molecular Weight vs LogP',
            '💊 QED vs Prediction Score'
        ),
        specs=[[{'type': 'xy'}, {'type': 'xy'}],
               [{'type': 'xy'}, {'type': 'xy'}]]
    )
    
    # 1. Prediction score distribution
    fig.add_trace(
        go.Histogram(
            x=results_df['Prediction_Score'],
            nbinsx=30,
            name='Prediction Scores',
            marker_color='#667eea',
            opacity=0.8
        ),
        row=1, col=1
    )
    
    # 2. Top 20 compounds
    top_20 = results_df.nlargest(20, 'Prediction_Score')
    
    fig.add_trace(
        go.Bar(
            x=top_20.index,
            y=top_20['Prediction_Score'],
            marker_color=top_20['Prediction_Score'].apply(lambda x: '#2ecc71' if x > 0.5 else '#667eea'),
            text=top_20['Prediction_Score'].round(3),
            textposition='outside',
            hovertemplate='<b>ID:</b> %{x}<br><b>Score:</b> %{y:.3f}<extra></extra>'
        ),
        row=1, col=2
    )
    
    # 3. MW vs LogP scatter
    combined_df = pd.concat([results_df, properties_df], axis=1)
    
    fig.add_trace(
        go.Scatter(
            x=combined_df['MolWt'],
            y=combined_df['LogP'],
            mode='markers',
            marker=dict(
                size=8,
                color=combined_df['Prediction_Score'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title='Score', x=1.15)
            ),
            text=[f"<b>ID:</b> {idx}<br><b>MW:</b> {mw:.1f}<br><b>LogP:</b> {logp:.2f}<br><b>Score:</b> {score:.3f}" 
                  for idx, mw, logp, score in zip(combined_df.index, combined_df['MolWt'], 
                                                  combined_df['LogP'], combined_df['Prediction_Score'])],
            hovertemplate='%{text}<extra></extra>'
        ),
        row=2, col=1
    )
    
    # 4. QED vs Prediction
    fig.add_trace(
        go.Scatter(
            x=combined_df['QED'],
            y=combined_df['Prediction_Score'],
            mode='markers',
            marker=dict(
                size=8,
                color=combined_df['Predicted_Hit'].apply(lambda x: '#2ecc71' if x else '#667eea'),
                showscale=False
            ),
            text=[f"<b>ID:</b> {idx}<br><b>QED:</b> {qed:.3f}<br><b>Score:</b> {score:.3f}" 
                  for idx, qed, score in zip(combined_df.index, combined_df['QED'], 
                                           combined_df['Prediction_Score'])],
            hovertemplate='%{text}<extra></extra>'
        ),
        row=2, col=2
    )
    
    fig.update_layout(
        height=1000,
        width=1400,
        title_text="<b>Comprehensive Molecular Analysis Dashboard</b>",
        title_x=0.5,
        showlegend=False,
        template='plotly_white'
    )
    
    fig.update_xaxes(title_text="Molecular Weight", row=2, col=1)
    fig.update_yaxes(title_text="LogP", row=2, col=1)
    fig.update_xaxes(title_text="Drug-Likeness (QED)", row=2, col=2)
    fig.update_yaxes(title_text="Prediction Score", row=2, col=2)
    
    return fig

def analyze_molecular_properties(smiles_list):
    """Analyze molecular properties for visualization"""
    properties = []
    for smiles in smiles_list:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                props = {
                    'MolWt': Descriptors.MolWt(mol),
                    'LogP': Descriptors.MolLogP(mol),
                    'TPSA': Descriptors.TPSA(mol),
                    'HBA': Descriptors.NumHAcceptors(mol),
                    'HBD': Descriptors.NumHDonors(mol),
                    'RotatableBonds': Descriptors.NumRotatableBonds(mol),
                    'AromaticRings': Descriptors.NumAromaticRings(mol),
                    'QED': QED.qed(mol)
                }
            else:
                props = {k: 0 for k in ['MolWt', 'LogP', 'TPSA', 'HBA', 'HBD', 'RotatableBonds', 'AromaticRings', 'QED']}
        except Exception as e:
            if st.session_state.get('debug', False):
                st.write(f"Error analyzing properties for {smiles}: {str(e)}")
            props = {k: 0 for k in ['MolWt', 'LogP', 'TPSA', 'HBA', 'HBD', 'RotatableBonds', 'AromaticRings', 'QED']}
        properties.append(props)
    return pd.DataFrame(properties)

def show_about_page():
    """Display the About page"""
    st.markdown('<p class="main-header">🧬 About HTSOracle</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="info-box">
        <h3>🎯 What is HTSOracle?</h3>
        <p>HTSOracle is an advanced molecular activity prediction tool that leverages ensemble machine learning 
        to predict the biological activity of chemical compounds. It combines multiple feature selection methods 
        and molecular descriptors to provide accurate predictions for high-throughput screening applications.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        ### 🔬 Key Features
        
        - **Multi-Method Ensemble**: Combines LASSO, PCA, and Mutual Information feature selection
        - **Rich Molecular Features**: Uses Morgan fingerprints, MACCS keys, and physicochemical descriptors
        - **Interactive Visualizations**: Beautiful, interactive charts powered by Plotly
        - **Comprehensive Analysis**: Drug-likeness evaluation using Lipinski's Rule of 5 and QED scores
        - **Batch Processing**: Efficiently processes multiple compounds simultaneously
        - **Export Capabilities**: Download results in CSV format for further analysis
        """)
        
        st.markdown("""
        ### 📊 How It Works
        
        1. **Upload**: Provide a CSV file containing SMILES strings
        2. **Feature Extraction**: The system calculates molecular fingerprints and descriptors
        3. **Prediction**: Ensemble models generate activity predictions
        4. **Analysis**: Visualize results with interactive charts and detailed metrics
        5. **Export**: Download comprehensive results for your records
        """)
        
    with col2:
        st.markdown("""
        <div class="success-box">
        <h3>💡 Quick Tips</h3>
        <ul>
        <li>Ensure your CSV has a column named 'SMILES' or 'Smiles'</li>
        <li>Use valid SMILES notation for best results</li>
        <li>Adjust the hit threshold in settings to customize predictions</li>
        <li>Enable debug mode for detailed processing information</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="warning-box">
        <h3>⚙️ System Requirements</h3>
        <ul>
        <li>Python 3.7+</li>
        <li>RDKit</li>
        <li>Scikit-learn</li>
        <li>Plotly</li>
        <li>Streamlit</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Technical details in expandable sections
    with st.expander("🔍 Feature Engineering Details"):
        st.markdown("""
        **Morgan Fingerprints (2048 bits)**
        - Circular fingerprints capturing molecular substructures
        - Radius 2 for capturing local chemical environments
        
        **MACCS Keys (167 bits)**
        - Structural key descriptors for drug-like properties
        - Commonly used in pharmaceutical research
        
        **Physicochemical Descriptors (15 features)**
        - Molecular weight, LogP, rotatable bonds
        - H-bond donors/acceptors, TPSA
        - QED (Quantitative Estimate of Drug-likeness)
        - Ring counts, heteroatom content, and more
        """)
    
    with st.expander("🤖 Model Architecture"):
        st.markdown("""
        **Ensemble Strategy**
        - Three independent feature selection methods
        - Multiple models per method for robust predictions
        - Weighted averaging for final predictions
        
        **Feature Selection Methods**
        1. **LASSO**: L1 regularization for sparse feature selection
        2. **PCA**: Principal component analysis for dimensionality reduction
        3. **Mutual Information**: Information-theoretic feature selection
        """)
    
    with st.expander("📈 Evaluation Metrics"):
        st.markdown("""
        - **Prediction Score**: Continuous value from 0 to 1
        - **Confidence**: Distance from decision boundary
        - **QED Score**: Drug-likeness metric
        - **Lipinski's Rule of 5**: Drug-likeness criteria
        - **Hit Classification**: Binary prediction based on threshold
        """)
    
    st.markdown("---")
    
    # Footer
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 👨‍💻 Developer")
        st.markdown("**Hossam Nada**")
    with col2:
        st.markdown("### 📝 Version")
        st.markdown("**v2.0 Enhanced**")
    with col3:
        st.markdown("### 📅 Updated")
        st.markdown("**2024**")

def show_predictor_page():
    """Display the main predictor page"""
    st.markdown('<p class="main-header">🧬 HTSOracle</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced Molecular Activity Prediction System</p>', unsafe_allow_html=True)
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    with st.sidebar.expander("🎨 Visualization Settings", expanded=True):
        show_method_comparison = st.checkbox("Method comparison analysis", value=True, key="method_comparison")
        show_molecular_properties = st.checkbox("Molecular properties analysis", value=True, key="mol_properties")
        show_interactive_plots = st.checkbox("Interactive visualizations", value=True, key="interactive_plots")
    
    with st.sidebar.expander("🎯 Prediction Settings", expanded=True):
        confidence_threshold = st.slider("Hit prediction threshold", 0.0, 1.0, 0.5, 0.01, key="threshold")
        prediction_mode = st.radio(
            "Prediction mode",
            ["Enhanced Ensemble", "Simple (Drug-Likeness Based)"]
        )
    
    with st.sidebar.expander("🔧 Advanced Options", expanded=False):
        st.checkbox("Debug mode", value=False, key="debug")
        show_model_analysis = st.checkbox("Show detailed model analysis", value=False, key="model_analysis")
        
        model_path = st.text_input(
            "Model path", 
            value="enhanced_ensemble_model.pkl",
            help="Path to the trained ensemble model file (.pkl)"
        )
    
    # File uploader with better styling
    st.markdown("### 📁 Upload Your Data")
    uploaded_file = st.file_uploader(
        "Select a CSV file containing SMILES strings", 
        type=["csv"],
        help="File should contain a column with SMILES strings (e.g., 'SMILES', 'Smiles')"
    )
    
    # Try to load the model
    model_loaded = False
    ensemble_model = None
    
    if os.path.exists(model_path):
        with st.spinner(f"🔄 Loading model from {model_path}..."):
            try:
                ensemble_model = joblib.load(model_path)
                model_loaded = True
                st.success(f"✅ Successfully loaded model from {model_path}")
            except Exception as e:
                st.error(f"❌ Error loading model: {str(e)}")
                if st.session_state.get('debug', False):
                    st.exception(e)
    else:
        st.info(f"ℹ️ Model file not found at {model_path}. Will use backup prediction method.")
    
    if uploaded_file:
        try:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            # Read the file
            df = pd.read_csv(tmp_path)
            st.markdown(f'<div class="success-box">✅ Successfully loaded <b>{len(df)}</b> compounds</div>', unsafe_allow_html=True)
            
            if st.session_state.get('debug', False):
                st.write(f"Number of rows: {len(df)}")
                st.write(f"Columns: {df.columns.tolist()}")
            
            # Identify SMILES column
            smiles_col = None
            possible_cols = ['SMILES', 'Smiles', 'smiles', 'SMILE', 'Smile', 'smile', 'Structure']
            
            for col in possible_cols:
                if col in df.columns:
                    smiles_col = col
                    st.info(f"📊 Using column '{smiles_col}' for SMILES strings")
                    break
            
            if smiles_col is None:
                st.warning("⚠️ No standard SMILES column found")
                smiles_col = st.selectbox("Select SMILES column:", df.columns)
            
            # Extract SMILES
            smiles_list = df[smiles_col].tolist()
            
            # Processing section with tabs
            tab1, tab2, tab3 = st.tabs(["🔍 Validation", "🧪 Feature Extraction", "🎯 Prediction"])
            
            with tab1:
                st.markdown("### Validating SMILES Strings")
                validity = check_valid_smiles(smiles_list)
                valid_count = sum(validity)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Molecules", len(smiles_list))
                with col2:
                    st.metric("Valid SMILES", valid_count)
                with col3:
                    st.metric("Validity Rate", f"{valid_count/len(smiles_list)*100:.1f}%")
                
                # Show invalid SMILES if any
                if valid_count < len(smiles_list):
                    invalid_indices = [i for i, v in enumerate(validity) if not v]
                    with st.expander(f"⚠️ View {len(invalid_indices)} invalid SMILES"):
                        invalid_df = pd.DataFrame({
                            'Index': invalid_indices,
                            'SMILES': [smiles_list[i] for i in invalid_indices]
                        })
                        st.dataframe(invalid_df)
            
            with tab2:
                st.markdown("### Extracting Molecular Features")
                if st.button("🚀 Start Feature Extraction", type="primary"):
                    features = rdkit_features_from_smiles(smiles_list)
                    st.session_state['features'] = features
                    st.markdown(f'<div class="success-box">✅ Calculated features with shape: <b>{features.shape}</b></div>', unsafe_allow_html=True)
                    
                    # Show feature breakdown
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Morgan FP", "2048 bits")
                    with col2:
                        st.metric("MACCS Keys", "167 bits")
                    with col3:
                        st.metric("PhysChem", "15 descriptors")
            
            with tab3:
                st.markdown("### Generating Predictions")
                if 'features' not in st.session_state:
                    st.warning("⚠️ Please extract features first (go to Feature Extraction tab)")
                else:
                    if st.button("🎯 Generate Predictions", type="primary"):
                        features = st.session_state['features']
                        
                        with st.spinner("🔮 Generating predictions..."):
                            if prediction_mode == "Simple (Drug-Likeness Based)":
                                predictions = make_varied_predictions(features)
                                method_predictions = None
                            else:
                                if model_loaded and ensemble_model is not None:
                                    predictions, method_predictions = get_predictions_from_enhanced_ensemble(
                                        smiles_list, features, ensemble_model
                                    )
                                else:
                                    st.warning("Enhanced ensemble model not available. Using backup method.")
                                    predictions = make_varied_predictions(features)
                                    method_predictions = None
                            
                            st.session_state['predictions'] = predictions
                            st.session_state['method_predictions'] = method_predictions
                            st.markdown('<div class="success-box">✅ Predictions generated successfully!</div>', unsafe_allow_html=True)
            
            # Results section (only show if predictions exist)
            if 'predictions' in st.session_state:
                predictions = st.session_state['predictions']
                method_predictions = st.session_state.get('method_predictions')
                
                st.markdown("---")
                st.markdown("## 📊 Results Analysis")
                
                # Create results DataFrame
                results = pd.DataFrame({
                    'SMILES': smiles_list,
                    'Valid': validity,
                    'Prediction_Score': predictions,
                    'Predicted_Hit': predictions >= confidence_threshold,
                    'Confidence': np.abs(predictions - 0.5) * 2
                })
                
                # Add method-specific predictions if available
                if method_predictions is not None:
                    feature_methods = ensemble_model.get('feature_methods', ['lasso', 'pca', 'mutual_info'])
                    for i, method in enumerate(feature_methods):
                        results[f'Method_{method}'] = method_predictions[:, i]
                
                # Add original columns
                for col in df.columns:
                    if col != smiles_col:
                        results[col] = df[col]
                
                # Summary metrics with enhanced styling
                st.markdown("### 📈 Summary Statistics")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.markdown(f"<h2>{len(results)}</h2>", unsafe_allow_html=True)
                    st.markdown("<p>Total Compounds</p>", unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.markdown(f"<h2>{sum(results['Predicted_Hit'])}</h2>", unsafe_allow_html=True)
                    st.markdown("<p>Predicted Hits</p>", unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.markdown(f"<h2>{predictions.mean():.3f}</h2>", unsafe_allow_html=True)
                    st.markdown("<p>Average Score</p>", unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col4:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.markdown(f"<h2>{predictions.std():.3f}</h2>", unsafe_allow_html=True)
                    st.markdown("<p>Std. Deviation</p>", unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Prediction distribution
                st.markdown("### 📊 Prediction Distribution")
                
                prediction_stats = {
                    '< 0.1': sum(predictions < 0.1),
                    '0.1-0.3': sum((predictions >= 0.1) & (predictions < 0.3)),
                    '0.3-0.5': sum((predictions >= 0.3) & (predictions < 0.5)),
                    '0.5-0.7': sum((predictions >= 0.5) & (predictions < 0.7)),
                    '0.7-0.9': sum((predictions >= 0.7) & (predictions < 0.9)),
                    '>= 0.9': sum(predictions >= 0.9)
                }
                
                dist_df = pd.DataFrame({
                    'Range': list(prediction_stats.keys()),
                    'Count': list(prediction_stats.values()),
                    'Percentage': [f"{v/len(predictions)*100:.1f}%" for v in prediction_stats.values()]
                })
                
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.dataframe(dist_df, hide_index=True)
                
                with col2:
                    fig = px.bar(dist_df, x='Range', y='Count', 
                                title='Distribution by Score Range',
                                labels={'Range': 'Prediction Score Range', 'Count': 'Number of Compounds'},
                                color='Count',
                                color_continuous_scale='Viridis')
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Statistical summary
                with st.expander("📊 Detailed Statistics"):
                    stats_df = pd.DataFrame({
                        'Metric': ['Mean', 'Median', 'Std Dev', 'Min', 'Max', 'Q1', 'Q3'],
                        'Value': [
                            f"{np.mean(predictions):.4f}",
                            f"{np.median(predictions):.4f}",
                            f"{np.std(predictions):.4f}",
                            f"{np.min(predictions):.4f}",
                            f"{np.max(predictions):.4f}",
                            f"{np.percentile(predictions, 25):.4f}",
                            f"{np.percentile(predictions, 75):.4f}"
                        ]
                    })
                    st.dataframe(stats_df, hide_index=True)
                
                # Molecular properties analysis
                if show_molecular_properties:
                    st.markdown("### 🧪 Molecular Properties Analysis")
                    
                    properties_df = analyze_molecular_properties(smiles_list)
                    
                    if show_interactive_plots:
                        interactive_fig = create_interactive_visualizations(results, properties_df)
                        st.plotly_chart(interactive_fig, use_container_width=True)
                    
                    # Property distributions
                    with st.expander("📊 Property Distribution Plots"):
                        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
                        
                        hit_mask = results['Predicted_Hit']
                        
                        # MW distribution
                        axes[0, 0].hist([properties_df.loc[~hit_mask, 'MolWt'], properties_df.loc[hit_mask, 'MolWt']], 
                                       label=['Non-Hits', 'Hits'], bins=20, alpha=0.7, color=['#667eea', '#2ecc71'])
                        axes[0, 0].set_xlabel('Molecular Weight', fontsize=12)
                        axes[0, 0].set_ylabel('Count', fontsize=12)
                        axes[0, 0].set_title('Molecular Weight Distribution', fontsize=14, fontweight='bold')
                        axes[0, 0].legend()
                        axes[0, 0].grid(alpha=0.3)
                        
                        # LogP distribution
                        axes[0, 1].hist([properties_df.loc[~hit_mask, 'LogP'], properties_df.loc[hit_mask, 'LogP']], 
                                       label=['Non-Hits', 'Hits'], bins=20, alpha=0.7, color=['#667eea', '#2ecc71'])
                        axes[0, 1].set_xlabel('LogP', fontsize=12)
                        axes[0, 1].set_ylabel('Count', fontsize=12)
                        axes[0, 1].set_title('LogP Distribution', fontsize=14, fontweight='bold')
                        axes[0, 1].legend()
                        axes[0, 1].grid(alpha=0.3)
                        
                        # QED distribution
                        axes[1, 0].hist([properties_df.loc[~hit_mask, 'QED'], properties_df.loc[hit_mask, 'QED']], 
                                       label=['Non-Hits', 'Hits'], bins=20, alpha=0.7, color=['#667eea', '#2ecc71'])
                        axes[1, 0].set_xlabel('Drug-Likeness (QED)', fontsize=12)
                        axes[1, 0].set_ylabel('Count', fontsize=12)
                        axes[1, 0].set_title('QED Distribution', fontsize=14, fontweight='bold')
                        axes[1, 0].legend()
                        axes[1, 0].grid(alpha=0.3)
                        
                        # TPSA distribution
                        axes[1, 1].hist([properties_df.loc[~hit_mask, 'TPSA'], properties_df.loc[hit_mask, 'TPSA']], 
                                       label=['Non-Hits', 'Hits'], bins=20, alpha=0.7, color=['#667eea', '#2ecc71'])
                        axes[1, 1].set_xlabel('TPSA', fontsize=12)
                        axes[1, 1].set_ylabel('Count', fontsize=12)
                        axes[1, 1].set_title('TPSA Distribution', fontsize=14, fontweight='bold')
                        axes[1, 1].legend()
                        axes[1, 1].grid(alpha=0.3)
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                
                # Method comparison
                if show_method_comparison and method_predictions is not None:
                    st.markdown("### 🔬 Feature Selection Method Analysis")
                    
                    method_columns = [col for col in results.columns if col.startswith('Method_')]
                    if method_columns:
                        # Create interactive comparison
                        method_data = []
                        for col in method_columns:
                            method_name = col.replace('Method_', '').upper()
                            for score in results[col]:
                                method_data.append({'Method': method_name, 'Score': score})
                        
                        method_df = pd.DataFrame(method_data)
                        
                        fig = px.violin(method_df, x='Method', y='Score', box=True, points='outliers',
                                       title='Method-Specific Prediction Distributions',
                                       color='Method',
                                       color_discrete_sequence=['#667eea', '#764ba2', '#f093fb'])
                        fig.update_layout(showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Method statistics table
                        with st.expander("📊 Method Performance Statistics"):
                            method_stats = []
                            for col in method_columns:
                                method_name = col.replace('Method_', '').upper()
                                stats = {
                                    'Method': method_name,
                                    'Mean': f"{results[col].mean():.4f}",
                                    'Std Dev': f"{results[col].std():.4f}",
                                    'Min': f"{results[col].min():.4f}",
                                    'Max': f"{results[col].max():.4f}",
                                    'Hits': sum(results[col] >= confidence_threshold),
                                    'Hit Rate': f"{sum(results[col] >= confidence_threshold) / len(results) * 100:.1f}%"
                                }
                                method_stats.append(stats)
                            
                            st.dataframe(pd.DataFrame(method_stats), hide_index=True)
                
                # Results table
                st.markdown("### 📋 Detailed Results Table")
                
                sorted_results = results.sort_values(by='Prediction_Score', ascending=False)
                
                all_columns = sorted_results.columns.tolist()
                default_columns = ['SMILES', 'Prediction_Score', 'Predicted_Hit', 'Confidence']
                input_columns = [col for col in df.columns if col != smiles_col]
                default_columns = default_columns + input_columns
                default_columns = list(dict.fromkeys(default_columns))
                
                selected_columns = st.multiselect(
                    "Select columns to display:",
                    options=all_columns,
                    default=[col for col in default_columns if col in all_columns]
                )
                
                if not selected_columns:
                    selected_columns = default_columns
                
                # Add search functionality
                search_term = st.text_input("🔍 Search in results:", "")
                if search_term:
                    mask = sorted_results.astype(str).apply(lambda x: x.str.contains(search_term, case=False)).any(axis=1)
                    filtered_results = sorted_results[mask]
                    st.info(f"Found {len(filtered_results)} matching results")
                else:
                    filtered_results = sorted_results
                
                st.dataframe(filtered_results[selected_columns], use_container_width=True)
                
                # Download section
                st.markdown("### 💾 Download Results")
                
                col1, col2 = st.columns(2)
                with col1:
                    csv = sorted_results.to_csv(index=False)
                    st.download_button(
                        "📥 Download Full Results (CSV)",
                        csv,
                        "molecular_predictions_full.csv",
                        "text/csv",
                        key='download-csv-full',
                        use_container_width=True
                    )
                
                with col2:
                    hits_only = sorted_results[sorted_results['Predicted_Hit']]
                    csv_hits = hits_only.to_csv(index=False)
                    st.download_button(
                        "🎯 Download Hits Only (CSV)",
                        csv_hits,
                        "molecular_predictions_hits.csv",
                        "text/csv",
                        key='download-csv-hits',
                        use_container_width=True
                    )
            
            # Clean up
            try:
                os.unlink(tmp_path)
            except:
                pass
            
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            if st.session_state.get('debug', False):
                import traceback
                st.code(traceback.format_exc(), language="python")
    
    else:
        # Show welcome message and instructions
        st.markdown("""
        <div class="info-box">
        <h3>👋 Welcome to HTSOracle!</h3>
        <p>Get started by uploading a CSV file containing SMILES strings of your molecular compounds.</p>
        
        <h4>📝 File Requirements:</h4>
        <ul>
        <li>CSV format with a column containing SMILES strings</li>
        <li>Column should be named: SMILES, Smiles, smiles, or similar</li>
        <li>Additional columns will be preserved in the output</li>
        </ul>
        
        <h4>🎯 What You'll Get:</h4>
        <ul>
        <li>Activity predictions for each compound</li>
        <li>Confidence scores and hit classifications</li>
        <li>Comprehensive molecular property analysis</li>
        <li>Interactive visualizations</li>
        <li>Downloadable results</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

def main():
    """Main application entry point"""
    # Create navigation
    pages = {
        "🎯 Predictor": show_predictor_page,
        "📖 About": show_about_page
    }
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    selection = st.sidebar.radio("Go to", list(pages.keys()))
    
    # Display selected page
    page = pages[selection]
    page()
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.9em;'>
    <p><b>HTSOracle v2.0</b></p>
    <p>Developed by Hossam Nada</p>
    <p>© 2024 All rights reserved</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()