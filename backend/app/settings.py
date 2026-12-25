import os
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/app.db")
ALLOW_ORIGINS = os.getenv("ALLOW_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
