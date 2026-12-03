# Portfolio Data Science de Koffi Brejnev AKOUMANI

Data Scientist, diplômé d'un Mastère Data & Intelligence Artificielle (Bac+5). Projets menés de bout en bout,
de la donnée brute au modèle déployé, avec CI/CD, tests et documentation des limites.

[LinkedIn](https://www.linkedin.com/in/akbrejnev) · [Profil GitHub](https://github.com/akbrejnev200-rgb)

## Projets phares

| Projet | Ce qu'il montre | Stack | Démo |
|---|---|---|---|
| [**Détection AML - MLOps sur Vertex AI**](06-MLOps-Vertex-AI) | Scoring de risque de blanchiment sur données très déséquilibrées (0,75 % des comptes étiquetés suspects), pipeline Vertex AI avec enregistrement conditionnel au Model Registry, CI/CD GitHub Actions sans secret stocké, Model Card | GCP (BigQuery, Vertex AI, Cloud Run), XGBoost, FastAPI, Docker | [Ouvrir](https://aml-suspect-scoring-demo-69646548838.us-central1.run.app) |
| [**NeoGarden Assistant - RAG**](04-Generative-AI-Applications/neogarden-assistant) | Assistant conversationnel qui cite ses sources et refuse quand l'information manque, garde-fous anti-injection, évaluation LLM-as-a-judge, tests unitaires en CI | LangChain, FAISS, CamemBERT, OpenRouter, pytest | - |
| [**Pilotage prédictif de la performance opérationnelle**](01-Machine-Learning/pilotage-predictif-sg) | Projet de mémoire : prévision des volumes, charge par ETP, risque de retard et détection d'anomalies, pipeline PostgreSQL bronze → silver → gold, app Dash. *Données 100 % synthétiques.* | PostgreSQL, SARIMAX, XGBoost, Isolation Forest, SHAP, Dash | [Ouvrir](https://pilotage-predictif-sg.onrender.com) |

## Autres projets

| Projet | Domaine | Stack | Démo |
|---|---|---|---|
| [PlantGuard AI](https://github.com/akbrejnev200-rgb/plantguard-ai) | Vision : détection de maladies des plantes (EfficientNetB0, transfer learning) | TensorFlow, Streamlit | [Ouvrir](https://plantguard-ai-1.streamlit.app/) |
| [Banking77 Intent Router](https://github.com/akbrejnev200-rgb/banking77-intent-router) | NLP : classification de 77 intentions clients bancaires | scikit-learn, NLTK, Streamlit | [Ouvrir](https://banking77-intent-router-mgkdtpmzzvkqmjldzbnnpt.streamlit.app/) |
| [Flight Delay](https://github.com/akbrejnev200-rgb/flight-delay-app) | Prédiction et analyse des retards aériens US | scikit-learn, Streamlit | [Ouvrir](https://flight-delay-app-xrr9auhhzwalgp66xvwabt.streamlit.app/) |
| [Loan Approval](https://github.com/akbrejnev200-rgb/loan-approval-app) | Scoring d'octroi de prêt | scikit-learn, Streamlit | [Ouvrir](https://loan-approval-app-txp6suqmdfpxuuqkmspb9s.streamlit.app/) |

## Projet d'équipe

| Projet | Description | Ma contribution |
|---|---|---|
| [KYC AI Solutions](https://github.com/lvt1959/KYC_AI_Solutions) | Pipeline de vérification d'identité bancaire en 4 personnes : cadrage et classification du document, détection de 33 champs (YOLO11), lecture de la date d'expiration (docTR), comparaison de visages, rapport final par LLM, application Streamlit | Conception et prototype de la comparaison selfie / photo d'identité (YOLO + ArcFace) et de la génération du rapport KYC par LLM (OpenRouter) |

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| [01-Machine-Learning](01-Machine-Learning) | Données tabulaires, séries temporelles, classification |
| [02-Deep-Learning](02-Deep-Learning) | Vision par ordinateur |
| [03-NLP-and-Transformers](03-NLP-and-Transformers) | Classification de texte |
| [04-Generative-AI-Applications](04-Generative-AI-Applications) | RAG et applications LLM |
| [06-MLOps-Vertex-AI](06-MLOps-Vertex-AI) | Industrialisation sur Google Cloud |

Les projets PlantGuard, Banking77, Flight Delay et Loan Approval sont dans leurs propres dépôts (liens ci-dessus).
