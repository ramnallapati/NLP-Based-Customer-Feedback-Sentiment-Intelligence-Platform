
flowchart TB
    USER[Business Users]

    subgraph PRESENTATION["Presentation Layer"]
        UI[Streamlit Dashboard]
    end

    subgraph BACKEND["Backend Layer"]
        API[FastAPI Application]
        AUTH[Authentication and RBAC]
        SERVICE[Business Services]
    end

    subgraph NLP["NLP Intelligence Layer"]
        PRE[Text Preprocessing]
        ML[Traditional ML]
        DL[Deep Learning]
        TRANS[Transformers]
        ABSA[Aspect Based Sentiment]
        EMO[Emotion Detection]
        TOPIC[Topic Classification]
    end

    subgraph STORAGE["Storage Layer"]
        DB[(PostgreSQL)]
        MODEL[Model Artifacts]
        MLFLOW[MLflow Registry]
    end

    USER --> UI
    UI --> API
    API --> AUTH
    AUTH --> SERVICE
    SERVICE --> PRE
    PRE --> ML
    PRE --> DL
    PRE --> TRANS
    ML --> SERVICE
    DL --> SERVICE
    TRANS --> SERVICE
    SERVICE --> ABSA
    SERVICE --> EMO
    SERVICE --> TOPIC
    SERVICE --> DB
    SERVICE --> MODEL
    MODEL --> MLFLOW
    DB --> SERVICE
    SERVICE --> API
