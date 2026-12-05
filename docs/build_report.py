"""Rebuild the academic PDF from measured artifacts (pip install reportlab)."""
import json
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts"
m = json.loads((A / "metrics.json").read_text())
p = json.loads((A / "local_example.json").read_text())
d = pd.read_csv(A / "drift.csv")
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="Cover", fontSize=25, leading=30, alignment=TA_CENTER, textColor=colors.HexColor("#12334F")))
styles.add(ParagraphStyle(name="Center", fontSize=13, leading=20, alignment=TA_CENTER))
styles["Heading1"].textColor = colors.HexColor("#12334F")
styles["BodyText"].fontSize = 11
styles["BodyText"].leading = 16
story = []


def para(s, style="BodyText"):
    story.append(Paragraph(s, styles[style]))
    story.append(Spacer(1, .28*cm))


def heading(s):
    para(s, "Heading1")


def fig(name, width=15*cm, height=9*cm):
    img = Image(str(A/name))
    img._restrictSize(width, height)
    story.append(img)
    story.append(Spacer(1, .3*cm))


def table(rows):
    t = Table(rows, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#12334F")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#EDF4F9"),colors.white]),("BOTTOMPADDING",(0,0),(-1,-1),8),("TOPPADDING",(0,0),(-1,-1),8)]))
    story.append(t)


para("Université Mohammed V – ENSAM Rabat", "Center")
para("Ingénierie numérique en Data Science et Intelligence Artificielle", "Center")
story.append(Spacer(1, 3*cm))
para("Prédiction explicable du risque de défaut de crédit", "Cover")
para("Mini-projet MLOps et Cloud computing", "Center")
story.append(Spacer(1, 2*cm))
para("Réalisé par : Rim BENAMAR et Soufiane FAKR", "Center")
para("Encadré par : Pr. El Qadi", "Center")
para("Année universitaire 2026–2027 · Semestre 5", "Center")
story.append(PageBreak())
heading("1. Contexte et architecture")
para("L’objectif est de construire un prototype de classification du risque de crédit qui ne se limite pas à une probabilité. Il associe trois niveaux d’explicabilité : importance globale, justification locale et surveillance de la dérive des explications.")
para("Chaîne : données UCI → préparation → XGBoost → SHAP TreeExplainer → MLflow Tracking et Registry → FastAPI → surveillance PSI et Evidently.")
heading("2. Données et entraînement")
para("Le fichier German Credit Data contient 1 000 observations et 20 attributs. La cible historique « mauvais crédit » (300 dossiers) est utilisée comme proxy du défaut. Le découpage stratifié, fixé par la graine 42, comprend 600 dossiers d'entraînement, 200 de référence et 200 de test. L'encodage one-hot est appris exclusivement sur le train ; le jeu de référence n'est pas utilisé pour ajuster le modèle.")
para("XGBoost combine des arbres de décision de faible profondeur (3), 180 estimateurs et un taux d’apprentissage de 0,04. Le seuil de classification est fixé à 0,5. L'objectif est une démonstration reproductible, non une optimisation exhaustive.")
table([["Métrique","Test indépendant"],["ROC AUC",f'{m["roc_auc"]:.3f}'],["Average precision",f'{m["pr_auc"]:.3f}'],["Exactitude",f'{100*m["accuracy"]:.1f} %'],["Brier",f'{m["brier"]:.3f}'],["Rappel défaut",f'{100*m["classification_report"]["1"]["recall"]:.1f} %']])
para(f'Matrice de confusion : {m["confusion_matrix"]}. Le modèle détecte 32 des 60 mauvais crédits et en manque 28 : cette limite interdit toute conclusion de fiabilité bancaire. Le score ROC AUC mesure la capacité de classement, pas la calibration.')
story.append(PageBreak())
heading("3. Explicabilité globale")
para("SHAP décompose la sortie brute des arbres en une base et des contributions additives. Les indicatrices one-hot sont regroupées par variable d'origine en additionnant leurs contributions. Le classement global utilise la moyenne des valeurs absolues sur le test.")
fig("global_importance.png")
para("Le statut du compte courant domine (0,647), suivi de la durée du crédit (0,383), de l’historique (0,302), du montant (0,268) et de l’épargne (0,244). Ces résultats décrivent le comportement du modèle, sans démontrer un lien causal.")
fig("shap_summary.png",height=10*cm)
story.append(PageBreak())
heading("4. Explicabilité locale")
para(f'Le dossier d’exemple obtient une probabilité de {p["probability_default"]*100:.1f} %. La classe prédite est {p["prediction"]} au seuil 0,5. La valeur de base est {p["base_log_odds"]:.3f} en log-odds.')
table([["Facteur","Valeur","SHAP","Sens"]]+[[x["feature"],str(x["value"]),f'{x["shap"]:+.3f}',x["direction"]] for x in p["top_factors"]])
fig("local_waterfall.png",height=10*cm)
para("Les contributions positives augmentent le score brut, les négatives le réduisent. La somme de toutes les contributions ajoutée à la base reconstitue la marge ; sa sigmoïde donne exactement la probabilité, à l'erreur numérique près. Le top-3 retient les plus grandes valeurs absolues, mais ne suffit pas à reconstruire la probabilité.")
heading("5. Intégration MLOps")
para("Chaque entraînement crée un run MLflow, enregistre les paramètres, métriques, graphiques et un bundle contenant le préprocesseur, le modèle et TreeExplainer. Le registre CreditDefaultXAI relie une version au bundle d’explication via un tag. L’API construit les explications à partir de ce même bundle, ce qui évite un décalage entre modèle et explainer.")
story.append(PageBreak())
heading("6. Surveillance de la dérive")
para("Le PSI compare les histogrammes de contributions SHAP signées entre référence et données courantes. Les intervalles sont définis par les quantiles de référence, avec lissage pour éviter log(0). Les seuils 0,10 et 0,25 sont indicatifs. Le scénario normal utilise le test ; le scénario décalé impose un statut A11, une durée de 48 mois et un montant de 10 000 DM.")
table([["Scénario","Stable","Surveillance","Alerte"]]+[[s]+[str(int(((d.scenario==s)&(d.status==t)).sum())) for t in ["stable","watch","alert"]] for s in ["normal","shifted"]])
fig("drift.png",height=8*cm)
para("Le scénario normal ne génère aucune alerte au seuil 0,25. Le scénario décalé en produit 16 sur 20 ; les trois variables modifiées sont les plus affectées. Des interactions peuvent déplacer les contributions des autres variables. Le rapport Evidently complète l'analyse avec une méthode statistique distincte.")
para("En exploitation, /monitoring/live conserve jusqu'à 500 explications et calcule le PSI à partir de 30 demandes. Un PSI élevé déclenche une investigation : contrôler les données, les métriques lorsque les labels sont disponibles et les biais ; ne pas réentraîner automatiquement.")
story.append(PageBreak())
heading("7. API et validation")
para("POST /predict valide les 20 attributs et renvoie la probabilité, la classe et les trois facteurs principaux, ainsi que toutes les contributions. GET /health vérifie le chargement. Le dashboard permet de tester un dossier, lire les résultats globaux et surveiller les alertes.")
para("Les tests pytest vérifient le format des données, l'additivité des SHAP, le PSI sur des distributions identiques ou décalées, les entrées invalides, le top-3 et le monitoring. Le workflow GitHub Actions installe, contrôle le lint, entraîne et teste. Docker fournit un environnement reproductible.")
heading("8. Limites et perspectives")
para("L'échantillon historique est limité et ne représente pas une population bancaire actuelle. Certaines variables peuvent induire des biais. Il faut vérifier équité, calibration, stabilité temporelle et confidentialité avant tout usage réel. Le PSI ne mesure ni la causalité ni directement la baisse de performance.")
para("Le bonus XAI + GenAI propose /explain-text : une verbalisation déterministe est disponible sans service externe ; un modèle Ollama local peut être activé pour reformuler les faits SHAP. La génération reste distincte de la prédiction et son texte doit être vérifié. Aucun test de modèle Ollama réel n'a été effectué.")
heading("Références")
para("Hofmann, H. (1994). Statlog (German Credit Data). UCI. DOI : 10.24432/C5NC77 (CC BY 4.0).")
para("Lundberg, S. M. et Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.")
para("Molnar, C. Interpretable Machine Learning. christophm.github.io/interpretable-ml-book.")
para("Documentation technique : mlflow.org/docs ; shap.readthedocs.io ; docs.evidentlyai.com ; fastapi.tiangolo.com.")


def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor("#B5C8D7"))
    canvas.line(2*cm,1.5*cm,19*cm,1.5*cm)
    canvas.setFont("Helvetica",9)
    canvas.drawString(2*cm,1.05*cm,"ENSAM Rabat  |  Credit XAI  |  BENAMAR & FAKR")
    canvas.drawRightString(19*cm,1.05*cm,str(doc.page))


SimpleDocTemplate(str(ROOT/"docs/Rapport_Credit_XAI.pdf"), pagesize=(21*cm,29.7*cm), topMargin=1.8*cm,bottomMargin=2*cm,leftMargin=2*cm,rightMargin=2*cm).build(story,onFirstPage=footer,onLaterPages=footer)
