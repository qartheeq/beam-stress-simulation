FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY __init__.py model.py app.py ./tideway/
COPY static ./tideway/static
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["python","-m","uvicorn","tideway.app:app","--host","0.0.0.0","--port","8000","--ws-max-size","8192","--workers","1"]
