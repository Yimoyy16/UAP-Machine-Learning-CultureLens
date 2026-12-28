# Lightweight 24/7 Production Docker Image for CulturaLens AI (Render Free 512 MB RAM / Hugging Face / Fly.io)
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8501

WORKDIR /app

# C++ & OpenMP runtime libraries required by Google AI Edge LiteRT & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libc++1 \
    libc++abi1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Lean production dependencies (~150 MB RAM at runtime using FP16 TFLite)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    streamlit>=1.40.0 \
    ai-edge-litert>=2.0.0 \
    pandas>=2.2.0 \
    numpy>=1.26.0 \
    pillow>=10.0.0 \
    plotly>=5.24.0

COPY .streamlit ./.streamlit
COPY app.py dataset_loader.py ./
COPY utils ./utils
COPY manifests/label_map.json manifests/unlabeled_predict.csv manifests/cloud_samples.csv manifests/test.csv ./manifests/
COPY data/unlabeled_predict ./data/unlabeled_predict
COPY data/cloud_samples ./data/cloud_samples
COPY reports ./reports
COPY results/*.csv results/*.npz ./results/
COPY models/custom_cnn.tflite models/mobilenetv2.tflite models/resnet50.tflite models/ensemble_config.json models/ood_stats.npz ./models/

# Build-time verification: confirm LiteRT loads all 3 FP16 TFLite models cleanly
RUN python -c "from ai_edge_litert.interpreter import Interpreter; \
    [Interpreter(model_path=p).allocate_tensors() for p in ('models/custom_cnn.tflite', 'models/mobilenetv2.tflite', 'models/resnet50.tflite')]; \
    print('LiteRT + All 3 CulturaLens AI TFLite Models Verified OK')"

RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 8501

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
