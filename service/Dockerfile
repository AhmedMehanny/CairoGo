FROM python:3.13-slim

WORKDIR /app

COPY service/requirements.txt /app/service/requirements.txt
RUN pip install --no-cache-dir -r /app/service/requirements.txt

# The build context is the team folder root; model artifacts and policy files are required at runtime.
COPY . /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
USER 10001:10001
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
