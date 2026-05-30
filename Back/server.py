# Fichier: D:\M2\decision_tree_credit\Back\server.py
# Version Finale - Détection intelligente de la cible
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import base64, io, os, traceback
import numpy as np

# Variables globales
trained_model = None
label_encoders = {}
feature_columns = []
target_column_name = None

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOADED_FILE_PATH = "temp_data.csv"

@app.get("/")
def read_root():
    return {"message": "Backend Decision Tree - Ready", "status": "ok"}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        print(f"📥 Réception du fichier: {file.filename}")
        contents = await file.read()
        with open(UPLOADED_FILE_PATH, "wb") as f:
            f.write(contents)
        
        df = pd.read_csv(UPLOADED_FILE_PATH)
        print(f"✅ Fichier chargé: {df.shape[0]} lignes, {df.shape[1]} colonnes")
        
        # Fix NaN pour JSON
        preview = df.head(10).replace({np.nan: None}).to_dict(orient="records")
        
        return {
            "status": "success",
            "filename": file.filename,
            "rows": len(df),
            "columns": list(df.columns),
            "preview": preview
        }
    except Exception as e:
        print(f"❌ Erreur upload: {e}")
        raise HTTPException(status_code=500, detail=str(e))

def detect_target_column(df):
    """
    Détecte intelligemment la variable cible pour une classification.
    Priorité : colonnes catégorielles avec peu de valeurs uniques.
    """
    # Mots-clés pour la cible (ordre de priorité)
    target_keywords_exact = ["class", "target", "label", "outcome", "default", "y", "response"]
    target_keywords_partial = ["risk", "status", "category", "group"]
    
    # 1. Chercher une correspondance EXACTE (insensible à la casse)
    cols_lower = {col.lower(): col for col in df.columns}
    for kw in target_keywords_exact:
        if kw in cols_lower:
            return cols_lower[kw]
    
    # 2. Chercher une correspondance PARTIELLE
    for col in df.columns:
        col_lower = col.lower()
        for kw in target_keywords_partial:
            if kw in col_lower:
                # Vérifier que ce n'est pas une colonne numérique continue
                if pd.api.types.is_numeric_dtype(df[col]):
                    if df[col].nunique() <= 10:  # Seulement si peu de valeurs uniques
                        return col
                else:
                    return col  # Colonne catégorielle
    
    # 3. Fallback : chercher une colonne catégorielle avec 2-10 classes
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            n_unique = df[col].nunique()
            if 2 <= n_unique <= 10:
                return col
    
    # 4. Dernier recours : dernière colonne SI elle a peu de classes
    last_col = df.columns[-1]
    if pd.api.types.is_numeric_dtype(df[last_col]):
        if df[last_col].nunique() <= 10:
            return last_col
    else:
        if 2 <= df[last_col].nunique() <= 10:
            return last_col
    
    # 5. Échec : lever une erreur explicite
    raise ValueError(f"Aucune variable cible détectée. Colonnes disponibles: {list(df.columns)}. Veuillez renommer votre colonne cible en 'class', 'target' ou 'risk'.")

@app.post("/analyze")
async def analyze_data():
    """Endpoint universel pour entraîner le modèle"""
    global trained_model, label_encoders, feature_columns, target_column_name
    
    print("🔍 Début de l'analyse...")
    
    if not os.path.exists(UPLOADED_FILE_PATH):
        raise HTTPException(status_code=400, detail="Aucun fichier uploadé.")
    
    try:
        # 1. Charger les données
        df = pd.read_csv(UPLOADED_FILE_PATH)
        print(f"📊 Données chargées: {df.shape}")
        
        # 2. 🧠 DÉTECTION INTELLIGENTE DE LA CIBLE
        target_col = detect_target_column(df)
        target_column_name = target_col
        print(f"✅ Cible détectée: '{target_col}' (classes: {df[target_col].nunique()})")
        
        # 3. Encodage robuste
        label_encoders = {}
        df_encoded = df.copy()
        
        # Cible
        le_target = LabelEncoder()
        if not pd.api.types.is_numeric_dtype(df_encoded[target_col]):
            df_encoded[target_col] = le_target.fit_transform(df_encoded[target_col].astype(str))
        label_encoders['target'] = le_target
        
        # Features
        for col in df_encoded.columns:
            if col == target_col: continue
            if not pd.api.types.is_numeric_dtype(df_encoded[col]):
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                label_encoders[col] = le
        
        # Conversion finale + gestion NaN
        for col in df_encoded.columns:
            if not pd.api.types.is_numeric_dtype(df_encoded[col]):
                df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce').fillna(0).astype('int64')
        
        X = df_encoded.drop(columns=[target_col])
        y = df_encoded[target_col]
        feature_columns = X.columns.tolist()
        
        print(f"📦 Features: {X.shape}, Target: {y.shape}")
        print(f"🎯 Classes: {sorted(y.unique().tolist())}")
        
        # Vérification : au moins 2 classes
        if len(y.unique()) < 2:
            raise HTTPException(status_code=400, detail="La variable cible ne contient qu'une seule classe.")
        
        # 4. Split & Train
        # Désactiver stratify si trop de classes ou classes déséquilibrées
        stratify_param = None
        if len(y.unique()) <= 10 and y.value_counts().min() >= 2:
            stratify_param = y
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=stratify_param
        )
        
        print("🌳 Entraînement du modèle...")
        clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42)
        clf.fit(X_train, y_train)
        trained_model = clf
        
        # 5. Évaluation
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        print(f"✅ Accuracy: {acc*100:.2f}%")
        
        # 6. Graphique
        print("🎨 Génération graphique...")
        plt.figure(figsize=(24, 14), dpi=200)
        plot_tree(
            clf, 
            feature_names=[str(c).replace('_', ' ')[:15] for c in X.columns], 
            class_names=['Classe 0', 'Classe 1'], 
            filled=True, 
            max_depth=2, 
            fontsize=10, 
            proportion=True
        )
        plt.title("Arbre de Décision - 2 premiers niveaux", fontsize=14, pad=20)
        
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", dpi=300)
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        
        # 7. Importance
        importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False).head(5)
        
        result = {
            "status": "success",
            "accuracy": round(acc * 100, 2),
            "report": report,
            "chart": f"data:image/png;base64,{image_base64}",
            "chart_type": "png",
            "top_features": importances.to_dict(),
            "target_column": target_col,
            "n_classes": int(y.nunique()),
            "class_names": label_encoders['target'].classes_.tolist(),
            "feature_columns": feature_columns
        }
        
        print("✅ Analyse terminée avec succès")
        return result
        
    except ValueError as e:
        # Erreur de détection de cible
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"❌ ERREUR CRITIQUE: {e}")
        print(error_trace)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
async def predict_new_client(client_data: dict):
    """Prédiction adaptative avec fuzzy matching"""
    global trained_model, label_encoders, feature_columns
    
    if trained_model is None:
        raise HTTPException(status_code=400, detail="Modèle non entraîné.")
    
    try:
        print("🔮 Nouvelle demande de prédiction...")
        
        input_df = pd.DataFrame(columns=feature_columns)
        input_df.loc[0] = 0
        
        for key, value in client_data.items():
            if key in feature_columns:
                col_name = key
            else:
                matches = [col for col in feature_columns if key.lower() in col.lower() or col.lower() in key.lower()]
                if matches:
                    col_name = matches[0]
                    print(f"  ℹ️ Correspondance: '{key}' → '{col_name}'")
                else:
                    print(f"  ⚠️ Colonne '{key}' ignorée")
                    continue
            
            if col_name in label_encoders:
                le = label_encoders[col_name]
                try:
                    val_str = str(value)
                    if val_str in le.classes_:
                        input_df.loc[0, col_name] = le.transform([val_str])[0]
                    else:
                        input_df.loc[0, col_name] = 0
                except Exception:
                    input_df.loc[0, col_name] = 0
            else:
                input_df.loc[0, col_name] = pd.to_numeric(value, errors='coerce') if value != "" else 0
        
        for col in feature_columns:
            input_df[col] = pd.to_numeric(input_df[col], errors='coerce').fillna(0).astype('int64')
        
        X_new = input_df[feature_columns]
        prediction = trained_model.predict(X_new)[0]
        probas = trained_model.predict_proba(X_new)[0]
        
        target_classes = label_encoders['target'].classes_
        prediction_label = target_classes[prediction] if prediction < len(target_classes) else "Inconnu"
        confidence = max(probas) * 100
        
        return {
            "status": "success",
            "prediction": int(prediction),
            "prediction_label": str(prediction_label),
            "confidence": round(confidence, 2),
            "probabilities": {str(c): round(float(p)*100, 2) for c, p in zip(target_classes, probas)},
            "used_features": list(client_data.keys())
        }
        
    except HTTPException:
        raise
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"❌ Erreur prediction: {e}")
        print(error_trace)
        raise HTTPException(status_code=500, detail=f"{str(e)}\n\nTrace: {error_trace}")

if __name__ == "__main__":
    import uvicorn
    print("🚀 Démarrage du serveur sur http://0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)