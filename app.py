import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski, Draw, rdMolDescriptors

st.set_page_config(page_title="ChemSol AI", page_icon="⚗️", layout="wide")

st.markdown("""
<style>
.stApp{background:#fff7e8;color:#111827}
.block-container{padding-top:2rem;max-width:1180px}
h1,h2,h3{color:#111827!important;letter-spacing:-1px}
.hero{background:#fff;border:2px solid #111827;border-radius:24px;padding:34px;box-shadow:8px 8px 0 #111827;margin-bottom:22px}
.badge{display:inline-block;background:#dcfce7;border:2px solid #111827;border-radius:999px;padding:5px 13px;font-weight:800;font-size:13px}
.hero h1{font-size:54px;line-height:1;margin:16px 0}
.hero h1 span{color:#ea580c}
.hero p{font-size:18px;color:#374151}
.tiles{display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}
.tile{width:70px;height:70px;border:2px solid #111827;border-radius:12px;display:flex;flex-direction:column;align-items:center;justify-content:center;font-weight:900}
.tile small{font-size:10px}.tile b{font-size:25px;line-height:1}
.c1{background:#bae6fd}.c2{background:#fecaca}.c3{background:#bbf7d0}.c4{background:#fde68a}.c5{background:#ddd6fe}.c6{background:#fed7aa}
.card{background:#fff;border:2px solid #111827;border-radius:18px;padding:20px;box-shadow:5px 5px 0 #111827;margin-bottom:16px}
.stat{background:#111827;color:#fff;border-radius:18px;padding:20px;text-align:center}
.stat b{font-size:34px;color:#fdba74;display:block}
.stButton>button{background:#ea580c;color:#fff;border:2px solid #111827;border-radius:999px;padding:12px 28px;font-weight:900;box-shadow:4px 4px 0 #111827;width:100%}
.stButton>button:hover{background:#c2410c;color:#fff;transform:translate(2px,2px);box-shadow:2px 2px 0 #111827}
[data-testid="stMetric"]{background:#fff;border:2px solid #111827;border-radius:16px;padding:16px;box-shadow:4px 4px 0 #111827}
.stTabs [data-baseweb="tab-list"]{gap:8px}
.stTabs [data-baseweb="tab"]{background:#fff;border:2px solid #111827;border-radius:999px;padding:8px 18px;font-weight:800}
.stTabs [aria-selected="true"]{background:#111827;color:#fff}
code{color:#15803d!important}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
.stApp, .stApp p, .stApp span, .stApp label, .stApp li,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"],
[data-testid="stMetricLabel"], [data-testid="stMetricValue"],
[data-testid="stCaptionContainer"], .stTabs [data-baseweb="tab"]{
color:#111827!important;
}
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] *{
color:#ffffff!important;
}
.stButton>button, .stButton>button *{color:#ffffff!important}
.stat, .stat b{color:#ffffff!important}
.stat b{color:#fdba74!important}
input, textarea, [data-baseweb="select"]>div{
background:#ffffff!important;color:#111827!important;
border:2px solid #111827!important;border-radius:12px!important;
}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"]{
background:#ffffff!important;color:#111827!important;
}
[role="option"]{background:#ffffff!important;color:#111827!important}
[role="option"]:hover{background:#ffedd5!important}
[data-testid="stTable"], [data-testid="stDataFrame"]{
background:#ffffff!important;color:#111827!important;
border:2px solid #111827;border-radius:14px;
}
[data-testid="stAlert"]{border:2px solid #111827;border-radius:14px}
[data-testid="stAlert"] *{color:#111827!important}
header[data-testid="stHeader"]{background:transparent!important}
</style>
""", unsafe_allow_html=True)

MODEL_ID = "adityasahooofficial/chemsol-chemberta"
COMMON = {
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "Caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "Ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "Glucose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
}

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

def predict_solubility(smiles):
    inputs = tokenizer(smiles, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        output = model(**inputs)
    return round(float(output.logits.squeeze()), 3)

def verdict(score):
    if score > -1:
        return "🟢 Highly soluble in water"
    elif score > -3:
        return "🟡 Moderately soluble in water"
    return "🔴 Poorly soluble in water"

def show_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        st.error("Invalid SMILES. Please check and try again.")
        return
    score = predict_solubility(smiles)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card"><b>LAB REPORT • STRUCTURE</b></div>', unsafe_allow_html=True)
        st.image(Draw.MolToImage(mol, size=(380, 380)))
        st.code(smiles)
    with col2:
        st.metric("Predicted log solubility", score)
        st.success(verdict(score))
        st.markdown(f"""
        <div class="card">
        <b>Molecular weight:</b> {Descriptors.MolWt(mol):.1f}<br>
        <b>LogP:</b> {Crippen.MolLogP(mol):.2f} (lower = more water-loving)<br>
        <b>H-bond donors:</b> {Lipinski.NumHDonors(mol)}<br>
        <b>H-bond acceptors:</b> {Lipinski.NumHAcceptors(mol)}<br>
        <b>Rings:</b> {Lipinski.RingCount(mol)}<br>
        <b>Polar surface area:</b> {rdMolDescriptors.CalcTPSA(mol):.1f}
        </div>
        """, unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<span class="badge">● LIVE MODEL • CHEMBERTA • ESOL</span>
<h1>Will this molecule <span>dissolve?</span></h1>
<p>Predict water solubility instantly from SMILES, before expensive lab testing. Pick a molecule, click predict, understand why.</p>
<div class="tiles">
<div class="tile c1"><small>1</small><b>H</b><small>Hydrogen</small></div>
<div class="tile c3"><small>6</small><b>C</b><small>Carbon</small></div>
<div class="tile c5"><small>7</small><b>N</b><small>Nitrogen</small></div>
<div class="tile c2"><small>8</small><b>O</b><small>Oxygen</small></div>
<div class="tile c4"><small>16</small><b>S</b><small>Sulfur</small></div>
<div class="tile c6"><small>17</small><b>Cl</b><small>Chlorine</small></div>
</div>
</div>
""", unsafe_allow_html=True)

cols = st.columns(4)
for col, value, label in zip(cols, ["1.076", "0.716", "40.8%", "499"],
                             ["Test RMSE", "R² score", "Better than baseline", "Novel molecules"]):
    col.markdown(f'<div class="stat"><b>{value}</b>{label}</div>', unsafe_allow_html=True)

st.write("")
tab1, tab2, tab3 = st.tabs(["⚗️ Predict", "⚖️ Compare Molecules", "📊 About and Results"])

with tab1:
    choice = st.selectbox("Pick a common molecule", list(COMMON.keys()))
    custom = st.text_input("Or paste your own SMILES (optional)", placeholder="CC(=O)Oc1ccccc1C(=O)O")
    if st.button("Predict Solubility →"):
        show_molecule(custom.strip() if custom.strip() else COMMON[choice])

with tab2:
    col_a, col_b = st.columns(2)
    with col_a:
        name_a = st.selectbox("Molecule A", list(COMMON.keys()), index=4)
    with col_b:
        name_b = st.selectbox("Molecule B", list(COMMON.keys()), index=3)
    if st.button("Compare →"):
        mol_a, mol_b = Chem.MolFromSmiles(COMMON[name_a]), Chem.MolFromSmiles(COMMON[name_b])
        score_a, score_b = predict_solubility(COMMON[name_a]), predict_solubility(COMMON[name_b])
        col1, col2 = st.columns(2)
        for col, mol, name, score in [(col1, mol_a, name_a, score_a), (col2, mol_b, name_b, score_b)]:
            with col:
                st.image(Draw.MolToImage(mol, size=(300, 300)), caption=name)
                st.metric(name, score)
                st.write(verdict(score))
                st.write(f"LogP {Crippen.MolLogP(mol):.2f} • H-bond donors {Lipinski.NumHDonors(mol)}")
        winner = name_a if score_a > score_b else name_b
        st.success(f"More soluble: {winner}. Lower LogP and more H-bond donors help a molecule interact with water.")

with tab3:
    st.header("Tested on chemical families the model never saw.")
    st.write("ChemBERTa fine-tuned on ESOL (1,128 molecules), scaffold split 80:10:10. Leaky ESOL predicted column excluded.")
    st.table({"Model": ["Random Forest", "ChemBERTa (ours)"], "Test RMSE": [1.816, 1.076], "R2": [0.192, 0.716]})
    st.write("Generated 499 novel molecules from 30 seeds. 82 passed quality and stability filters.")
