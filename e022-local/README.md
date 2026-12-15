# E022: paquete para piloto técnico en SageMaker

**Candidato:** ECGFounder de 12 derivaciones congelado + regresión logística E022 combinada. Solo investigación y piloto supervisado. No se incluye un umbral ni se autoriza uso clínico, tratamiento, despliegue o transferencia de estudios.

## Por qué E022

- [E030 y E031](https://drive.google.com/drive/folders/1jHUSOiKckcFOJ1xu9l1NeNP4jPTIIVar): señal digital inconclusa. Con los mismos PDFs simulados y 966 alertas por rama, E022 detectó 519/962 frente a 458/962 de Mini (+6,34 pp, IC 95 % +4,13 a +8,32). El lector compartido dejó 899/4.827 sin puntuar. Esto compara las implementaciones probadas, no demuestra superioridad clínica.
- [E032](https://drive.google.com/drive/folders/1LREOcYsUBz5T9s5-I1DjZZVAFfD_eoqQ): combinado 519/962, solo trazado 520/962, solo tabular 420/962. Añadir datos tabulares al trazado no mostró una mejora (IC 95 % −0,86 a +1,01 pp); tampoco se demostró equivalencia. E022 combinado se prioriza porque se conservaron sus artefactos originales y ya se probó el flujo con el único PDF real emparejado. E032 no exportó la regresión de solo trazado.
- Falta una cohorte real independiente con múltiples pares ECG–eco para estimar cobertura, sensibilidad y calibración; el rechazo no es un negativo. No se ha ensayado el uso tabular como respaldo. El corte de FEVI ≤45 % describe la referencia del estudio, no el corte de alerta del modelo.

## Qué subir y a dónde

1. Construir la imagen Linux amd64 desde esta carpeta: `docker build --platform linux/amd64 --provenance=false --sbom=false -t pfg-e022-sagemaker:pilot-1 .`. O cargar la imagen local archivada si está incluida. Para una publicación posterior autorizada, etiquetar y subir la imagen a **ECR privado**. No subir el ZIP de entrega a SageMaker.
2. Subir `model.tar.gz` sin cambios a **S3 privado** y apuntar `ModelDataUrl` a ese objeto y `Image` a la imagen de ECR. Verificar SHA-256 y permisos antes del despliegue. SageMaker extrae el archivo en `/opt/ml/model`; la imagen recibe `serve`, escucha en 8080 y expone `/ping` y `/invocations`. [Contrato oficial](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html).
3. No invocar con PDFs: `pdf_adapter.from_pdf` se ejecuta del lado autorizado, con el lector Mortara existente. El código del lector no se redistribuye en este paquete; requiere la instalación interna de anonimizacion. El rechazo del lector no envía una solicitud. El JSON derivado todavía es información sanitaria; requiere autorización específica para transferirlo, control de accesos, cifrado y evitar capturas/logs de cuerpo. Revisar términos de [EchoNext](https://physionet.org/content/echonext/view-dua/1.1.1/) y del lector antes de llevar el flujo fuera del entorno autorizado. No se incluye dataset ni PDF clínico.

## Contrato de entrada

POST /invocations — application/json, un ECG, hasta 2 MiB. Solo las claves waveform_uv, observed y tabular. Matrices 12 × 5000 a 500 Hz, orden I, II, III, aVR, aVL, aVF, V1 a V6. Microvoltios en waveform_uv; observed contiene booleanos o 0/1. Mantener la máscara del lector: los tramos no observados no cuentan para la normalización. Tabular tiene age_at_ecg, sex (0/1), ventricular_rate, pr_interval, qrs_duration y qt_corrected, con null para ausentes. No incluir identificadores ni FEVI del eco. El lector compatible hasta ahora es Mortara vectorial; no garantiza compatibilidad con cualquier PDF.

Una respuesta 200 lleva status=scored, score (no calibrado como probabilidad clínica), target=lvef_lte_45 y research_only=true. Una entrada numérica no válida da 422 con status=unscored y sin puntaje. El cliente debe distinguir un rechazo del fallo de infraestructura. Este servidor serial de CPU es para un piloto de baja carga: no se comprobó concurrencia, cuotas, arranque ni tiempos en AWS.
