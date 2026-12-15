FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
WORKDIR /app
RUN python -m pip install --no-cache-dir torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install --no-cache-dir numpy==2.4.6 scipy==1.17.1 matplotlib==3.10.8
COPY inference.py serve.py ./
EXPOSE 8080
ENTRYPOINT ["python","/app/serve.py"]

