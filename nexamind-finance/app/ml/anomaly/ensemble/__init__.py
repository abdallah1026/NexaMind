# ┌─────────────────────────────────────────────────────────────┐
# │                    ANOMALY DETECTION SERVICE                 │
# │                                                              │
# │  What it does:                                               │
# │  - Flags unusual transactions                                │
# │  - Detects potential fraud                                   │
# │  - Identifies outliers in financial patterns                 │
# │  - Provides explainable results                              │
# └─────────────────────────────────────────────────────────────┘


# ┌─────────────────────────────────────────────────────────────┐
# │  ANOMALY DETECTION PIPELINE                                  │
# │                                                              │
# │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
# │  │ Statistical │  │   ML-Based  │  │   Pattern   │         │
# │  │  Methods    │  │   Methods   │  │  Matching   │         │
# │  ├─────────────┤  ├─────────────┤  ├─────────────┤         │
# │  │ • Z-Score   │  │ • Isolation │  │ • Duplicate │         │
# │  │ • IQR       │  │   Forest    │  │   Detection │         │
# │  │ • MAD       │  │ • Autoencoder│  │ • Round     │         │
# │  │             │  │ • One-Class │  │   Number    │         │
# │  │             │  │   SVM       │  │   Patterns  │         │
# │  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘         │
# │         │                │                 │                │
# │         └────────────────┼─────────────────┘                │
# │                          ▼                                  │
# │              ┌─────────────────────┐                        │
# │              │  Ensemble Scoring   │                        │
# │              │  & Explanation      │                        │
# │              └─────────────────────┘                        │
# └─────────────────────────────────────────────────────────────┘