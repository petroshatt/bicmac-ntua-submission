# Inference container used for the BIC-MAC submission.
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    WANDB_MODE=disabled \
    nnUNet_compile=f \
    nnUNet_results=/app/model \
    nnUNet_raw=/tmp/nnraw \
    nnUNet_preprocessed=/tmp/nnpre \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

COPY nnUNet_translation /app/nnUNet_translation
RUN pip install --no-cache-dir --break-system-packages --no-deps -e /app/nnUNet_translation

# Requires fold_0/checkpoint_final.pth (not included).
COPY model /app/model
COPY entrypoint.py /app/entrypoint.py

ENTRYPOINT ["python", "/app/entrypoint.py"]
