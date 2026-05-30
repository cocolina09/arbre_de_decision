# 🌳 Decision Tree - Credit Risk Analysis

Projet M2 - Analyse de risque de crédit bancaire par arbre de décision.

## 🚀 Fonctionnalités

- ✅ Upload de dataset CSV bancaire
- ✅ Entraînement automatique d'un Decision Tree Classifier
- ✅ Visualisation interactive de l'arbre de décision
- ✅ Métriques d'évaluation (Accuracy, Precision, Recall, F1)
- ✅ Simulation de prédiction pour un nouveau client
- ✅ Interface web moderne (React + Tailwind)

## 🛠️ Stack Technique

| Composant | Technologie |
|-----------|------------|
| Backend | Python 3.10+, FastAPI, scikit-learn, pandas |
| Frontend | React 18, Vite, Tailwind CSS, Axios |
| Visualisation | Matplotlib, plot_tree |
| Déploiement | Uvicorn (ASGI), CORS enabled |

## 📦 Installation

### Backend
```bash
cd Back
python -m venv venv
# Windows : venv\Scripts\activate
# Linux/Mac : source venv/bin/activate
pip install -r requirements.txt
python server.py