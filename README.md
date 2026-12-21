# CloudTrail Sentinel — Détection hybride d'anomalies AWS CloudTrail (IAM)

Projet de Fin de Module (PFM) — Cybersécurité & IA.  
**Auteure :** Khadija Bouallaoui (projet réalisé en solo)

CloudTrail Sentinel est un moteur de détection hybride d'anomalies sur des journaux **AWS CloudTrail (IAM)** agrégés par fenêtres temporelles (10 features numériques). Il combine :
1. **Baseline heuristique** (règles métier explicites)
2. **Isolation Forest** (détection non supervisée de signaux faibles / anomalies inédites)
3. **Random Forest** (classification supervisée des scénarios connus : `NORMAL`, `S1-A`, `S1-B`, `S1-C`)

L'application expose une API **FastAPI** et une console SOC interactive **Streamlit** permettant le triage des alertes, l'inspection détaillée d'une fenêtre et la consultation des métriques d'évaluation (`metrics.json`).

---

## 1. Prérequis

- **Python** 3.10+ (environnement virtuel `.venv`)
- **Git**

---

## 2. Installation et lancement (à froid)

```bash
git clone https://github.com/khadija-png1/CloudTrail-Sentinel.git
cd CloudTrail-Sentinel
python -m venv .venv
python -m pip install --upgrade pip
pip install -r requirements.txt
#TERMINAL 1 API 
python -m uvicorn src.cloudtrail_sentinel.api.main:app --host 127.0.0.1 --port 8000 --reload
#TERMINAL 2 STREAMLIT
python -m streamlit run src\cloudtrail_sentinel\ui\app.py --server.address 127.0.0.1 --server.port 8501
#TESTS AUTO 
python -m pytest -v
#« À chaque prédiction sur /predict/windows, l'API écrit une trace JSONL immuable dans artifacts/audit_decisions.jsonl avec l'horodatage UTC, la version du modèle, la décision SOC et le SHA-256 des features. On a ainsi la traçabilité complète des décisions sans exposer de données brutes ni versionner les logs locaux. »   