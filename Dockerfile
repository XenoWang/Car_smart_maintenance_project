# 基础镜像 (CPU); GPU 训练请换用 CUDA 基础镜像并按 README 安装 torch cu128
FROM python:3.12-slim

WORKDIR /app

# 先复制依赖声明层, 利用 Docker 缓存
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir .

COPY configs/ configs/
COPY scripts/ scripts/

ENV PYTHONUNBUFFERED=1 \
    SM_DATA_DIR=/app/data \
    SM_ARTIFACTS_DIR=/app/outputs/artifacts

ENTRYPOINT ["smart-maintenance"]
CMD ["--help"]
