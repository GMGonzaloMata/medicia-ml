# SHD: servicio de inferencia (cardiopatía estructural moderada o mayor)

**Modelo:** `shd-fusion`, objetivo `shd_moderate_or_greater`. Es un modelo de investigación: devuelve un **puntaje sin calibrar**, no una probabilidad de tener la enfermedad ni un diagnóstico. En la interfaz se lee como «posible hallazgo de apoyo clínico». No está validado clínicamente.

## Qué hace

Recibe la señal de un ECG en PDF ya extraída (12 derivaciones, 5000 muestras a 500 Hz, en µV, con la máscara de lo observado) y variables tabulares opcionales (edad, sexo, frecuencia ventricular, PR, QRS y QT corregido). Devuelve el puntaje. Las variables tabulares ausentes las completa el modelo internamente.

El contrato completo (entrada, respuestas y errores) está en `specs/013-modelo-shd-local/contracts/shd-inference.md` del repositorio `medicia`. No viaja ningún identificador de paciente, estudio o clínica, ni el PDF.

## Cómo funciona

- `serve.py` es el servicio. **Verifica las huellas SHA-256 del paquete del modelo antes de importar su código** y, si algo no coincide, termina sin escuchar. No registra cuerpos, mediciones ni puntajes.
- El paquete del modelo **no está en este repositorio**: los pesos y los artefactos nunca se versionan (ver `.gitignore`). `serve.py` lo lee de una carpeta (`--paquete`) o, en SageMaker, de `/opt/ml/model`.
- Las huellas fijadas están en `HUELLAS` dentro de `serve.py`. Si cambia el paquete, hay que actualizarlas y se considera una versión nueva.

## Usarlo en local (solo loopback)

```powershell
python -I -B serve.py --paquete <carpeta del paquete> --port 18082
```

Escucha en `127.0.0.1`. `GET /ping` devuelve `{"status":"ready","model":"shd-fusion"}` y `POST /invocations` recibe el JSON del contrato (hasta 2 MiB). Las pruebas son `test_serve.py`.

## Construir y empaquetar para SageMaker

1. **Artefacto.** Arma `model.tar.gz` con solo los archivos que tienen huella, después de verificarlos. Se niega a escribir dentro de un repositorio de git:

   ```powershell
   python -I empaquetar.py --paquete <carpeta del paquete> --salida <carpeta fuera de cualquier repositorio>
   ```

2. **Imagen.** Linux amd64, con la base fijada por digest. No contiene el modelo; SageMaker monta el artefacto en `/opt/ml/model`:

   ```powershell
   docker build --platform linux/amd64 --provenance=false --sbom=false -t medicia-dev-shd:0.1.0 .
   ```

   `--provenance=false --sbom=false` es obligatorio: sin eso, Docker sube un índice de manifiestos en lugar de una imagen simple y SageMaker la rechaza.

3. **Subir y encender.** Los pasos de ECR, S3 y Terraform están en `infra/DEPLOY-PDF-SHD.md` del repositorio `medicia`.

## Otras carpetas

- `extractor-context/`: contexto de construcción del extractor de PDF que corre en la EC2 de la demo (no es parte del modelo).
- `reader/`: copia del paquete de lectura y seudonimización de PDF (`anonimizacion`) que usa el extractor.
- `e022-local/` y `hvi-local/`: los otros dos modelos propios, con su propio README.
