# Démonstration orale — 5 minutes
1. Ouvrir le dashboard. Expliquer les 1000 dossiers UCI, le découpage 600/200/200, le modèle XGBoost et le seuil 0,5.
2. Exécuter un exemple de /predict dans Swagger. Montrer les trois facteurs, puis l'additivité : somme + base = log-odds, sigmoïde = probabilité.
3. Montrer le graphique global : expliquer la différence entre moyenne absolue SHAP et direction locale.
4. Ouvrir MLflow (port 5000). Afficher le run, métriques, xai/bundle.joblib, le registre CreditDefaultXAI et ses tags, puis monitoring.
5. Montrer le PSI normal versus shifted, et ouvrir Evidently. L'alerte signifie que les explications changent, pas que le modèle est devenu mauvais. Vérifier ensuite les résultats réels avec des labels lorsqu'ils arrivent.

## Questions possibles
- Pourquoi XGBoost ? Arbres boostés pour tabulaire et TreeExplainer exact pour la sortie brute.
- Pourquoi SHAP ? Décomposition additive par prédiction et vue agrégée globale.
- Pourquoi trois jeux ? Référence indépendante de l'entraînement ; test indépendant pour l'évaluation.
- Pourquoi simuler ? Vérifier que le dispositif identifie un changement connu sans attendre de données en production.
- Pourquoi un PSI élevé sur des variables non modifiées ? Les interactions du modèle et les répartitions des contributions peuvent changer.
- Pourquoi pas un taux de précision parfait ? Le dataset est petit, historique et le défaut incertain.
- Limite principale ? Pas une application bancaire réelle : vérifier biais, calibration, représentativité et performance avant tout déploiement.
