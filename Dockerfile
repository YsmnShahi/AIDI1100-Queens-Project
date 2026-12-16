FROM python:3.14-slim-trixie

WORKDIR /app

# OpenMP runtime for the native ML libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY main.py inference.py features.py ./
# Inference reuses model_frame and its A4 imports.
COPY finalize_model.py run_experiment.py build_training_data.py ./
COPY final_model/model.cbm final_model/metadata.json ./final_model/
COPY data/processed/queens_lots.csv ./data/processed/

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
