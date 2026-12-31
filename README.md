# ChemSol AI

AI molecule solubility predictor using a fine-tuned ChemBERTa transformer.

**Website:** https://aditya-sahoo-learner.github.io/chemsol-ai/
**Live App:** https://chemsol-ai-official.streamlit.app/

## Problem
Poor water solubility is a major reason drug candidates fail. Lab testing every molecule is slow and expensive. ChemSol AI predicts solubility instantly from a SMILES string.

## Features
- Predict log solubility for common molecules or custom SMILES
- Molecule structure visualization with RDKit
- Properties: molecular weight, LogP, H-bond donors/acceptors, rings, polar surface area
- Compare two molecules side by side
- Simple verdict: highly, moderately, or poorly soluble

## Model and Results
Fine-tuned ChemBERTa-77M-MTR on the ESOL dataset (1,128 molecules).
Evaluated with scaffold split 80:10:10, so test molecules come from chemical families never seen in training. The ESOL predicted solubility column was excluded to avoid data leakage.

| Model | Test RMSE | R2 |
|---|---|---|
| Random Forest | 1.816 | 0.192 |
| ChemBERTa (ours) | 1.076 | 0.716 |

40.8% improvement over baseline.

## Molecule Generation
Generated 499 novel candidate molecules from 30 seed molecules. 82 passed quality and stability filters.

## Tech Stack
Python, PyTorch, Hugging Face Transformers, RDKit, Streamlit

Model: https://huggingface.co/adityasahooofficial/chemsol-chemberta
