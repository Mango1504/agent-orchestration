FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt requirements-optional.txt .
RUN pip install --no-cache-dir -r requirements.txt -r requirements-optional.txt
COPY app ./app
COPY data/corpus ./data/corpus
COPY data/metrics.csv ./data/metrics.csv
ENV DATA_DIR=/srv/data/runtime
EXPOSE 8002
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]
