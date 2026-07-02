FROM python:3.13-slim

WORKDIR /app

# 安装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制源码
COPY main.py config.yaml ./
COPY src/ ./src/

# 运行
CMD ["python", "main.py", "--config", "config.yaml"]
