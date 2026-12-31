import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski, Draw, rdMolDescriptors

st.set_page_config(page_title="ChemSol AI", page_icon="🧪", layout="wide")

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
        return "Highly soluble in water"
    elif score > -3:
        return "Moderately soluble in water"
    return "Poorly soluble in water"

def show_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        st.error("Invalid SMILES. Please check and try again.")
        return
    score = predict_solubility(smiles)
    col1, col2 = st.columns(2)
    with col1:
        st.image(Draw.MolToImage(mol, size=(350, 350)), caption="Molecule structure")
    with col2:
        st.metric("Predicted log solubility", score)
        st.success(verdict(score))
        st.write(f"**Molecular weight:** {Descriptors.MolWt(mol):.1f}")
        st.write(f"**LogP:** {Crippen.MolLogP(mol):.2f} (lower = more water-loving)")
        st.write(f"**H-bond donors:** {Lipinski.NumHDonors(mol)}")
        st.write(f"**H-bond acceptors:** {Lipinski.NumHAcceptors(mol)}")
        st.write(f"**Rings:** {Lipinski.RingCount(mol)}")
        st.write(f"**Polar surface area:** {rdMolDescriptors.CalcTPSA(mol):.1f}")

st.title("🧪 ChemSol AI")
st.write("Predict how soluble a molecule is in water using a fine-tuned ChemBERTa model. Poor solubility is a major reason drug candidates fail, and lab testing is slow and expensive.")

tab1, tab2, tab3 = st.tabs(["Predict", "Compare Molecules", "About and Results"])

with tab1:
    choice = st.selectbox("Pick a common molecule", list(COMMON.keys()))
    custom = st.text_input("Or paste your own SMILES (optional)", placeholder="CC(=O)Oc1ccccc1C(=O)O")
    if st.button("Predict Solubility", type="primary"):
        show_molecule(custom.strip() if custom.strip() else COMMON[choice])

with tab2:
    col_a, col_b = st.columns(2)
    with col_a:
        name_a = st.selectbox("Molecule A", list(COMMON.keys()), index=4)
    with col_b:
        name_b = st.selectbox("Molecule B", list(COMMON.keys()), index=3)
    if st.button("Compare", type="primary"):
        mol_a = Chem.MolFromSmiles(COMMON[name_a])
        mol_b = Chem.MolFromSmiles(COMMON[name_b])
        score_a = predict_solubility(COMMON[name_a])
        score_b = predict_solubility(COMMON[name_b])
        col1, col2 = st.columns(2)
        with col1:
            st.image(Draw.MolToImage(mol_a, size=(300, 300)), caption=name_a)
            st.metric(name_a, score_a)
            st.write(verdict(score_a))
            st.write(f"LogP {Crippen.MolLogP(mol_a):.2f}, H-bond donors {Lipinski.NumHDonors(mol_a)}")
        with col2:
            st.image(Draw.MolToImage(mol_b, size=(300, 300)), caption=name_b)
            st.metric(name_b, score_b)
            st.write(verdict(score_b))
            st.write(f"LogP {Crippen.MolLogP(mol_b):.2f}, H-bond donors {Lipinski.NumHDonors(mol_b)}")
        winner = name_a if score_a > score_b else name_b
        st.success(f"More soluble: {winner}. In general, lower LogP and more H-bond donors help a molecule interact with water.")

with tab3:
    st.header("How it works")
    st.write("ChemBERTa transformer fine-tuned on the ESOL solubility dataset (1,128 molecules). Evaluated with scaffold split, so test molecules come from chemical families never seen in training.")
    st.table({
        "Model": ["Random Forest", "ChemBERTa (ours)"],
        "Test RMSE": [1.816, 1.076],
        "R2": [0.192, 0.716],
    })
    st.write("40.8% improvement over baseline. We also generated 499 novel candidate molecules, 82 passed quality and stability filters.")
