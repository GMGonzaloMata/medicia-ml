# HVI (E-018 combinado): paquete para piloto técnico en SageMaker

**Candidato:** ECGFounder de 12 derivaciones congelado + cabeza pequeña entrenada (protocolo `E018-founder-only-v1`, brazo `founder_probe`, época 9, la mejor del brazo combinado). Solo investigación y piloto supervisado. No se incluye umbral ni se autoriza uso clínico.

## Qué predice (y qué no)

- **Objetivo:** `lvwt_gte_13_flag`, espesor de pared del ventrículo izquierdo **≥ 13 mm** según el eco. No es masa indexada ni un diagnóstico de hipertrofia ventricular; en la interfaz debe leerse como «posible hipertrofia (pared ≥ 13 mm)».
- **Desempeño en validación interna:** AUROC 0,7425 (solo ECG: 0,7310), AP 0,3907, Brier 0,1370 sobre 4.626 estudios (877 positivos). No hay calibración: el score no es una probabilidad clínica (entrenado con BCE ponderada).
- **Límites declarados en el contrato:** exploratorio, «not clinical validation»; no se verificó solapamiento de pacientes entre fuentes de preentrenamiento y evaluación, ni la calibración de voltaje crudo, ni el aislamiento de la forma de onda del PDF original; la normalización se asume igual a la publicada por el desarrollador; se reutilizó una evaluación previa.
- **Sexo ausente:** la cabeza no tiene camino para sexo faltante, así que la respuesta es 422 `missing_sex` (sin puntaje) en lugar de inventar un valor. Las demás variables tabulares ausentes se imputan con la mediana de entrenamiento y marcadores de faltante, como en el entrenamiento.

## Diferencias con `e022-local`

Mismo preprocesamiento del ECG (normalización global sobre lo observado, 12 × 5000 a 500 Hz, máscara del lector) y mismo respaldo congelado (`net1d.py` y `12_lead_ECGFounder.pth`, mismos SHA-256). Cambia solo la cabeza: la cabeza de HVI recibe el embedding (1024) + la fracción observada de cada derivación (12) + 8 variables tabulares, y se evalúa en NumPy desde `hvi_model.npz` (sin pickle). La respuesta trae `model: hvi-combined` y `target: lvwt_gte_13_flag`.

## Archivos y pesos

Los pesos y artefactos **nunca se versionan** (ver `.gitignore`). `hvi_model.npz` se genera localmente:

```
python export_head.py --checkpoint epoch_0009.pt --contract contract.json --output hvi_model.npz
```

Imprime su SHA-256; ese valor está fijado en `PINS` de `inference.py`. El `.npz` no es reproducible bit a bit (marcas de tiempo del zip): si se vuelve a exportar hay que actualizar el pin, y cada versión del paquete debe conservar el archivo exacto que se fijó. El checkpoint de origen está fijado en `export_head.py` (`2c66e44c…4093`).

`python parity_check.py --artifacts <carpeta> --checkpoint epoch_0009.pt` compara la cabeza NumPy con el `FounderHead` de PyTorch del cuaderno (200 casos sintéticos y el camino completo con el respaldo real). Diferencia máxima observada: 2,4e-7.

## Construir y empaquetar

1. Imagen: `docker build --platform linux/amd64 --provenance=false --sbom=false -t pfg-hvi-sagemaker:pilot-1 .`
2. Archivo del modelo: `python package_model.py --artifacts <carpeta con net1d.py, 12_lead_ECGFounder.pth y hvi_model.npz> --output model.tar.gz`. Verifica cada miembro contra `PINS` e imprime el SHA-256 del `.tar.gz`.
3. Seguir los mismos pasos de `e022-local` para ECR privado y S3 privado. El JSON derivado de un PDF sigue siendo información sanitaria. Revisar los términos de EchoNext/PhysioNet y de ECGFounder antes de desplegar un modelo derivado; es responsabilidad de quien despliega.

## Contrato

Idéntico al de `e022-local` (POST `/invocations`, JSON, hasta 2 MiB, claves `waveform_uv`, `observed`, `tabular`), con la salvedad de `sex` obligatorio. 200 → `status=scored`, `score`, `research_only=true`. 422 → `status=unscored` con `reason`. Sin registro del cuerpo de las solicitudes. Servidor serial de CPU para baja carga; no se midió concurrencia ni arranque en AWS.
