# 常用任务入口 (Windows 无 make 时可直接执行对应命令, 见 README)
.PHONY: install data extract train evaluate recommend test lint format mlflow

VENV := .venv
ifeq ($(OS),Windows_NT)
PY := $(VENV)/Scripts/python
else
PY := $(VENV)/bin/python
endif

install:          ## 安装开发依赖 (可编辑模式)
	$(PY) -m pip install -e ".[dev,notebook,download]"

data:             ## 下载缺失数据集
	$(PY) scripts/download_data.py

extract:          ## 解压 VED 动态数据分卷
	$(PY) scripts/extract_ved.py

train:            ## 训练模型 (默认 vehicle_maintenance + module_weights)
	$(PY) -m smart_maintenance.cli train

evaluate:         ## 查看当前数据集和实验的分类报告
	$(PY) -m smart_maintenance.cli evaluate

recommend:        ## 生成离线规则演示表
	$(PY) -m smart_maintenance.cli recommend

test:             ## 运行单元测试
	$(PY) -m pytest

lint:             ## 静态检查
	$(PY) -m ruff check src tests

format:           ## 格式化代码
	$(PY) -m ruff format src tests

mlflow:           ## 启动 MLflow 追踪服务
	docker compose up -d mlflow
