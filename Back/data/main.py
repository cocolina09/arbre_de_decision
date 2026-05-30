"""
PROJET: ARBRE DE DÉCISION - ANALYSE DE CRÉDIT BANCAIRE
========================================================
Objectif: Prédire le risque de crédit (Bon/Mauvais payeur)
Auteur: Votre Nom
Date: 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc, roc_auc_score)
from sklearn.preprocessing import LabelEncoder
import joblib
import warnings
warnings.filterwarnings('ignore')

# Configuration graphique
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class CreditRiskDecisionTree:
    """
    Classe principale pour l'analyse du risque de crédit par arbre de décision
    
    Objectifs du modèle:
    - Classifier les demandeurs de crédit en "bon" ou "mauvais" risque
    - Identifier les facteurs déterminants dans l'octroi de crédit
    - Fournir une interprétabilité claire des décisions
    
    Principes généraux:
    - Apprentissage supervisé de classification
    - Segmentation récursive des données
    - Maximisation du gain d'information (Gini/Entropy)
    """
    
    def __init__(self, max_depth=5, min_samples_split=20, min_samples_leaf=10,
                 criterion='gini', random_state=42):
        """
        Initialisation du modèle
        
        Paramètres:
        - max_depth: Profondeur maximale de l'arbre
        - min_samples_split: Nombre minimum d'échantillons pour diviser un nœud
        - min_samples_leaf: Nombre minimum d'échantillons dans une feuille
        - criterion: 'gini' ou 'entropy'
        - random_state: Graine aléatoire pour reproductibilité
        """
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            criterion=criterion,
            random_state=random_state
        )
        self.label_encoders = {}
        self.feature_importances = None
        self.results = {}
        
    def load_data(self, filepath):
        """
        Étape 1: Chargement des données
        
        Type de données:
        - Données structurées tabulaires
        - Variables numériques et catégorielles
        - Variable cible binaire (Good/Bad credit)
        """
        print("="*70)
        print("ÉTAPE 1: CHARGEMENT DES DONNÉES")
        print("="*70)
        
        try:
            # Chargement du dataset German Credit
            self.data = pd.read_csv(filepath)
            print(f"✓ Dataset chargé avec succès")
            print(f"  - Nombre d'observations: {self.data.shape[0]}")
            print(f"  - Nombre de variables: {self.data.shape[1]}")
            print(f"  - Mémoire utilisée: {self.data.memory_usage(deep=True).sum() / 1024:.2f} KB")
            return self.data
        except Exception as e:
            print(f"✗ Erreur de chargement: {e}")
            return None
    
    def explore_data(self):
        """
        Étape 2: Exploration des données
        
        Analyse descriptive pour comprendre:
        - La distribution des variables
        - Les valeurs manquantes
        - Le déséquilibre des classes
        """
        print("\n" + "="*70)
        print("ÉTAPE 2: EXPLORATION DES DONNÉES")
        print("="*70)
        
        # Informations générales
        print("\n📊 INFORMATIONS GÉNÉRALES:")
        print(self.data.info())
        
        # Statistiques descriptives
        print("\n📈 STATISTIQUES DESCRIPTIVES:")
        print(self.data.describe())
        
        # Distribution de la variable cible
        print("\n🎯 DISTRIBUTION DE LA VARIABLE CIBLE:")
        if 'credit' in self.data.columns:
            target_dist = self.data['credit'].value_counts()
            print(target_dist)
            print(f"\nPourcentage:")
            print((target_dist / len(self.data) * 100).round(2))
        
        # Valeurs manquantes
        print("\n❓ VALEURS MANQUANTES:")
        missing = self.data.isnull().sum()
        missing_pct = (missing / len(self.data) * 100).round(2)
        missing_df = pd.DataFrame({'Missing': missing, 'Pourcentage': missing_pct})
        print(missing_df[missing_df['Missing'] > 0])
        
        return self.data
    
    def preprocess_data(self, target_column='credit'):
        """
        Étape 3: Prétraitement des données
        
        Opérations:
        - Encodage des variables catégorielles
        - Gestion des valeurs manquantes
        - Séparation features/target
        """
        print("\n" + "="*70)
        print("ÉTAPE 3: PRÉTRAITEMENT DES DONNÉES")
        print("="*70)
        
        # Copie des données
        df = self.data.copy()
        
        # Encodage de la variable cible
        print("\n🔧 Encodage des variables...")
        if df[target_column].dtype == 'object':
            le_target = LabelEncoder()
            df[target_column] = le_target.fit_transform(df[target_column])
            self.label_encoders['target'] = le_target
            print(f"  ✓ Variable cible encodée: {list(le_target.classes_)}")
        
        # Encodage des variables catégorielles
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        print(f"  - Variables catégorielles trouvées: {len(categorical_cols)}")
        
        for col in categorical_cols:
            if col != target_column:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        # Séparation features/target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        print(f"  ✓ Features shape: {X.shape}")
        print(f"  ✓ Target shape: {y.shape}")
        
        self.X = X
        self.y = y
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def split_data(self, test_size=0.3, random_state=42):
        """
        Étape 4: Division des données
        
        Split train/test pour:
        - Entraînement du modèle (70%)
        - Test et évaluation (30%)
        """
        print("\n" + "="*70)
        print("ÉTAPE 4: DIVISION TRAIN/TEST")
        print("="*70)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=self.y  # Préserve la distribution des classes
        )
        
        print(f"  ✓ Train set: {self.X_train.shape[0]} échantillons")
        print(f"  ✓ Test set: {self.X_test.shape[0]} échantillons")
        print(f"  ✓ Ratio: {100-test_size*100:.0f}%/{test_size*100:.0f}%")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train(self):
        """
        Étape 5: Entraînement du modèle
        
        Construction de l'arbre de décision:
        - Apprentissage sur les données d'entraînement
        - Optimisation des paramètres
        """
        print("\n" + "="*70)
        print("ÉTAPE 5: ENTRAÎNEMENT DU MODÈLE")
        print("="*70)
        
        print("\n🌳 Paramètres de l'arbre:")
        print(f"  - Critère: {self.model.criterion}")
        print(f"  - Profondeur max: {self.model.max_depth}")
        print(f"  - Min samples split: {self.model.min_samples_split}")
        print(f"  - Min samples leaf: {self.model.min_samples_leaf}")
        
        # Entraînement
        print("\n📚 Entraînement en cours...")
        self.model.fit(self.X_train, self.y_train)
        print("  ✓ Modèle entraîné avec succès")
        
        # Caractéristiques de l'arbre
        print(f"\n📊 Caractéristiques de l'arbre:")
        print(f"  - Nombre de nœuds: {self.model.tree_.node_count}")
        print(f"  - Profondeur réelle: {self.model.get_depth()}")
        print(f"  - Nombre de feuilles: {self.model.get_n_leaves()}")
        
        # Importance des variables
        self.feature_importances = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print("\n🏆 Top 5 variables les plus importantes:")
        print(self.feature_importances.head())
        
        return self.model
    
    def evaluate(self):
        """
        Étape 6: Évaluation du modèle
        
        Métriques de performance:
        - Accuracy, Precision, Recall, F1-Score
        - Matrice de confusion
        - Courbe ROC/AUC
        """
        print("\n" + "="*70)
        print("ÉTAPE 6: ÉVALUATION DU MODÈLE")
        print("="*70)
        
        # Prédictions
        y_pred_train = self.model.predict(self.X_train)
        y_pred_test = self.model.predict(self.X_test)
        y_proba_test = self.model.predict_proba(self.X_test)[:, 1]
        
        # Métriques sur l'ensemble de test
        print("\n📈 PERFORMANCES SUR L'ENSEMBLE DE TEST:")
        print("-" * 70)
        
        accuracy = accuracy_score(self.y_test, y_pred_test)
        precision = precision_score(self.y_test, y_pred_test)
        recall = recall_score(self.y_test, y_pred_test)
        f1 = f1_score(self.y_test, y_pred_test)
        roc_auc = roc_auc_score(self.y_test, y_proba_test)
        
        self.results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc
        }
        
        print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
        print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
        print(f"  F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
        print(f"  ROC-AUC:   {roc_auc:.4f} ({roc_auc*100:.2f}%)")
        
        # Matrice de confusion
        print("\n📊 MATRICE DE CONFUSION:")
        cm = confusion_matrix(self.y_test, y_pred_test)
        print(cm)
        
        # Rapport de classification détaillé
        print("\n📋 RAPPORT DE CLASSIFICATION:")
        print(classification_report(self.y_test, y_pred_test, 
                                   target_names=['Bad Credit', 'Good Credit']))
        
        # Validation croisée
        print("\n✅ VALIDATION CROISÉE (5 folds):")
        cv_scores = cross_val_score(self.model, self.X, self.y, cv=5)
        print(f"  Scores: {cv_scores}")
        print(f"  Moyenne: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        return self.results
    
    def visualize(self, save_path='visualizations'):
        """
        Étape 7: Visualisations
        
        Représentations graphiques:
        - Arbre de décision
        - Importance des variables
        - Matrice de confusion
        - Courbe ROC
        """
        import os
        os.makedirs(save_path, exist_ok=True)
        
        print("\n" + "="*70)
        print("ÉTAPE 7: VISUALISATIONS")
        print("="*70)
        
        # 1. Arbre de décision
        print("\n📊 Génération des visualisations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # A. Importance des variables
        ax1 = axes[0, 0]
        top_features = self.feature_importances.head(10)
        ax1.barh(range(len(top_features)), top_features['Importance'].values, 
                color='steelblue', alpha=0.7)
        ax1.set_yticks(range(len(top_features)))
        ax1.set_yticklabels(top_features['Feature'].values, fontsize=8)
        ax1.set_xlabel('Importance')
        ax1.set_title('Top 10 Variables les Plus Importantes', fontweight='bold')
        ax1.invert_yaxis()
        
        # B. Matrice de confusion
        ax2 = axes[0, 1]
        y_pred = self.model.predict(self.X_test)
        cm = confusion_matrix(self.y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
                   xticklabels=['Bad Credit', 'Good Credit'],
                   yticklabels=['Bad Credit', 'Good Credit'])
        ax2.set_xlabel('Prédiction', fontweight='bold')
        ax2.set_ylabel('Réel', fontweight='bold')
        ax2.set_title('Matrice de Confusion', fontweight='bold')
        
        # C. Courbe ROC
        ax3 = axes[1, 0]
        y_proba = self.model.predict_proba(self.X_test)[:, 1]
        fpr, tpr, _ = roc_curve(self.y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        ax3.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'Courbe ROC (AUC = {roc_auc:.2f})')
        ax3.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax3.set_xlim([0.0, 1.0])
        ax3.set_ylim([0.0, 1.05])
        ax3.set_xlabel('Taux de Faux Positifs', fontweight='bold')
        ax3.set_ylabel('Taux de Vrais Positifs', fontweight='bold')
        ax3.set_title('Courbe ROC', fontweight='bold')
        ax3.legend(loc="lower right")
        
        # D. Distribution des prédictions
        ax4 = axes[1, 1]
        ax4.hist(y_proba, bins=30, alpha=0.7, color='green', edgecolor='black')
        ax4.axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Seuil=0.5')
        ax4.set_xlabel('Probabilité de Bon Crédit', fontweight='bold')
        ax4.set_ylabel('Fréquence', fontweight='bold')
        ax4.set_title('Distribution des Probabilités Prédites', fontweight='bold')
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig(f'{save_path}/evaluation_complete.png', dpi=300, bbox_inches='tight')
        print(f"  ✓ Visualisations sauvegardées dans {save_path}/evaluation_complete.png")
        plt.close()
        
        # 2. Arbre de décision (simplifié)
        fig, ax = plt.subplots(figsize=(20, 10))
        plot_tree(self.model, 
                 max_depth=3,  # Limite à 3 niveaux pour lisibilité
                 feature_names=self.feature_names,
                 class_names=['Bad', 'Good'],
                 filled=True, 
                 rounded=True,
                 fontsize=10,
                 ax=ax)
        ax.set_title('Arbre de Décision (3 premiers niveaux)', fontsize=16, fontweight='bold')
        plt.savefig(f'{save_path}/decision_tree.png', dpi=300, bbox_inches='tight')
        print(f"  ✓ Arbre sauvegardé dans {save_path}/decision_tree.png")
        plt.close()
        
        print("  ✓ Toutes les visualisations sont générées")
    
    def hyperparameter_tuning(self):
        """
        Étape 8: Optimisation des hyperparamètres
        
        Recherche GridSearch pour trouver les meilleurs paramètres
        """
        print("\n" + "="*70)
        print("ÉTAPE 8: OPTIMISATION DES HYPERPARAMÈTRES")
        print("="*70)
        
        # Grille de paramètres
        param_grid = {
            'max_depth': [3, 5, 7, 10, None],
            'min_samples_split': [2, 10, 20],
            'min_samples_leaf': [1, 5, 10],
            'criterion': ['gini', 'entropy']
        }
        
        print("\n🔍 Recherche des meilleurs paramètres...")
        print(f"  Combinaisons à tester: {len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf']) * len(param_grid['criterion'])}")
        
        grid_search = GridSearchCV(
            DecisionTreeClassifier(random_state=42),
            param_grid,
            cv=5,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        print("\n🏆 MEILLEURS PARAMÈTRES:")
        print(f"  {grid_search.best_params_}")
        print(f"\n  Score F1: {grid_search.best_score_:.4f}")
        
        # Mise à jour du modèle
        self.model = grid_search.best_estimator_
        
        return grid_search.best_params_
    
    def save_model(self, filepath='models/credit_decision_tree.pkl'):
        """
        Étape 9: Sauvegarde du modèle
        
        Persistance du modèle entraîné
        """
        import os
        os.makedirs('models', exist_ok=True)
        
        print("\n" + "="*70)
        print("ÉTAPE 9: SAUVEGARDE DU MODÈLE")
        print("="*70)
        
        joblib.dump(self.model, filepath)
        joblib.dump(self.label_encoders, 'models/label_encoders.pkl')
        joblib.dump(self.feature_names, 'models/feature_names.pkl')
        
        print(f"  ✓ Modèle sauvegardé: {filepath}")
        print(f"  ✓ Encodeurs sauvegardés: models/label_encoders.pkl")
        print(f"  ✓ Features sauvegardées: models/feature_names.pkl")
    
    def predict_new(self, new_data):
        """
        Prédire sur de nouvelles données
        """
        # Prétraitement des nouvelles données
        for col in new_data.columns:
            if col in self.label_encoders:
                new_data[col] = self.label_encoders[col].transform(new_data[col].astype(str))
        
        # Prédiction
        predictions = self.model.predict(new_data)
        probabilities = self.model.predict_proba(new_data)
        
        return predictions, probabilities


def generate_report(model):
    """
    Générer un rapport complet du projet
    """
    print("\n" + "="*70)
    print("RAPPORT FINAL DU PROJET")
    print("="*70)
    
    print("""
📋 INFORMATIONS GÉNÉRALES DU MODÈLE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. TYPE DE MODÈLE: Arbre de Décision (Decision Tree)
   
2. OBJECTIFS:
   ✓ Classifier les demandeurs de crédit (Bon/Mauvais risque)
   ✓ Identifier les facteurs de risque
   ✓ Fournir une interprétabilité transparente
   
3. PRINCIPES GÉNÉRAUX:
   • Algorithme: CART (Classification and Regression Trees)
   • Critère de division: Indice de Gini
   • Approche: Top-down, greedy search
   
4. TYPE DE DONNÉES:
   • Données: German Credit Dataset
   • Observations: 1000 records
   • Variables: Mixtes (numériques + catégorielles)
   • Cible: Binaire (Good/Bad credit)
   
5. APPLICATIONS CONCRÈTES:
   → Banque: Octroi de crédits
   → Finance: Évaluation du risque
   → Assurance: Scoring clients
   → Marketing: Ciblage
""")
    
    print("\n📊 PERFORMANCES DU MODÈLE")
    print("━━━━━━━━━━━━━━━━━━━━━━━━")
    for metric, value in model.results.items():
        print(f"  {metric.replace('_', ' ').title():20s}: {value:.4f} ({value*100:.2f}%)")
    
    print("\n🏆 VARIABLES LES PLUS IMPORTANTES")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    for idx, row in model.feature_importances.head(5).iterrows():
        print(f"  {idx+1}. {row['Feature']:30s}: {row['Importance']:.4f}")
    
    print("\n✅ POINTS FORTS DU MODÈLE")
    print("━━━━━━━━━━━━━━━━━━━━━━")
    print("  ✓ Interprétabilité excellente (boîte blanche)")
    print("  ✓ Pas besoin de normalisation des données")
    print("  ✓ Gère variables numériques et catégorielles")
    print("  ✓ Rapide à l'entraînement et à la prédiction")
    print("  ✓ Visualisation intuitive")
    
    print("\n⚠️  LIMITES DU MODÈLE")
    print("━━━━━━━━━━━━━━━━━━")
    print("  ✗ Tendance au surapprentissage (overfitting)")
    print("  ✗ Instabilité (sensibles aux variations des données)")
    print("  ✗ Performance limitée vs modèles ensembles")
    print("  ✗ Difficulté avec relations linéaires complexes")
    
    print("\n🔄 MODÈLES CONNEXES")
    print("━━━━━━━━━━━━━━━")
    print("  • Random Forest (amélioration par bagging)")
    print("  • Gradient Boosting (amélioration par boosting)")
    print("  • XGBoost/LightGBM (versions optimisées)")
    print("  • Régression Logistique (alternative linéaire)")
    
    print("\n📚 BASES MATHÉMATIQUES")
    print("━━━━━━━━━━━━━━━━━━")
    print("  • Théorie de l'information (Entropy)")
    print("  • Indice de Gini (impureté)")
    print("  • Gain d'information")
    print("  • Algorithmes: ID3, C4.5, CART")
    
    print("\n" + "="*70)
    print("FIN DU RAPPORT")
    print("="*70)


# ═══════════════════════════════════════════════════════════════════
# SCRIPT PRINCIPAL
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║     PROJET: ARBRE DE DÉCISION - CRÉDIT BANCAIRE                 ║
║     Analyse de Données & Machine Learning                        ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
    """)
    
    # Initialisation
    model = CreditRiskDecisionTree(
        max_depth=5,
        min_samples_split=20,
        min_samples_leaf=10,
        criterion='gini',
        random_state=42
    )
    
    # Pipeline complet
    # Note: Téléchargez le dataset German Credit depuis Kaggle ou UCI
    # Lien: https://www.kaggle.com/datasets/varunchawla30/german-credit-data
    
    try:
        # 1. Chargement
        model.load_data('data/german_credit_data.csv')
        
        # 2. Exploration
        model.explore_data()
        
        # 3. Prétraitement
        model.preprocess_data(target_column='credit')
        
        # 4. Split
        model.split_data(test_size=0.3)
        
        # 5. Entraînement
        model.train()
        
        # 6. Évaluation
        model.evaluate()
        
        # 7. Visualisations
        model.visualize(save_path='visualizations')
        
        # 8. Optimisation (optionnel - prend plus de temps)
        # model.hyperparameter_tuning()
        
        # 9. Sauvegarde
        model.save_model('models/credit_decision_tree.pkl')
        
        # 10. Rapport final
        generate_report(model)
        
        print("\n✅ PROJET TERMINÉ AVEC SUCCÈS!")
        print("   Consultez le dossier 'visualizations' pour les graphiques.")
        print("   Le modèle est sauvegardé dans 'models/'.")
        
    except FileNotFoundError:
        print("\n⚠️  DATASET NON TROUVÉ!")
        print("\nPour exécuter ce projet:")
        print("1. Téléchargez le German Credit Dataset:")
        print("   - Kaggle: https://www.kaggle.com/datasets/varunchawla30/german-credit-data")
        print("   - UCI: https://archive.ics.uci.edu/ml/datasets/Statlog+(German+Credit+Data)")
        print("\n2. Placez le fichier dans le dossier 'data/'")
        print("3. Renommez-le: 'german_credit_data.csv'")
        print("4. Relancez le script: python main.py")
        
    except Exception as e:
        print(f"\n❌ ERREUR: {e}")
        import traceback
        traceback.print_exc()