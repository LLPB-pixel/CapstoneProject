# Evaluacion

Todo lo que hay aqui se genera con `scripts/evaluate_pipeline.py` sobre el split
de test (`data/processed/splits/test.csv`), que no se usa para entrenar ni
calibrar. No se inventan cifras: si una capa no esta disponible, aparece como
no disponible.

## Protocolo

- Muestreo balanceado 50/50 (ataques / benignos), semilla 42.
- Etiqueta positiva = ataque (`label == "bad"`).
- Metricas: precision, recall, F1, FPR y ROC-AUC.
- Latencias medidas por capa y total (media, p50, p95, p99) en CPU.
- Reproducir:

```bash
python scripts/evaluate_pipeline.py --samples 1000
```

## Entorno de esta evaluacion

| Capa | Estado | Motivo |
|---|---|---|
| Capa 1 (heuristico + TF-IDF) | Disponible | Modelo y umbrales en `data/models/tfidf/` |
| Capa 2 (DistilBERT) | No disponible | No hay checkpoint entrenado en el repo |
| Capa 3 (LLM judge) | No disponible | Sin `MISTRAL_API_KEY` ni `GROQ_API_KEY` |

Por tanto el "ensemble completo" de esta tabla coincide con la Capa 1: es el
comportamiento fail-safe real del pipeline cuando faltan capas.

## Resultados (n = 1000)

| Detector | Precision | Recall | F1 | FPR | AUC | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|
| Capa 1 (heuristico) | 0.8929 | 0.8500 | 0.8709 | 0.1020 | 0.9378 | 425 | 51 | 449 | 75 |
| TF-IDF solo (baseline) | 0.9796 | 0.9600 | 0.9697 | 0.0200 | 0.9944 | 480 | 10 | 490 | 20 |
| Capa 2 (DistilBERT) | no disponible | | | | | | | | |
| Capa 3 (LLM judge) | no disponible | | | | | | | | |

| Componente | media (ms) | p50 | p95 | p99 |
|---|---|---|---|---|
| Capa 1 | 151.09 | 124.02 | 324.21 | 564.01 |
| Capa 2 (no disponible) | 0.11 | 0.10 | 0.15 | 0.22 |
| Capa 3 (no disponible) | 0.01 | 0.01 | 0.01 | 0.02 |
| Total pipeline | 151.22 | 124.15 | 324.33 | 564.13 |

## Hallazgo principal: la agregacion heuristica pierde frente a su propio TF-IDF

El TF-IDF (F1 0.970) supera claramente al score heuristico combinado
(F1 0.871). La formula aditiva de pesos estaba infrautilizando la mejor senal.

Se calibro alternativas sobre validacion (1500 + 1500 muestras, sin GPT-2 para
aislar la parte lexica) y se midieron en test (1500 + 1500):

| Agregacion | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| Formula aditiva actual | 0.9241 | 0.8687 | 0.8955 | - |
| Stacking logistico calibrado | 0.9775 | 0.9560 | 0.9666 | 0.9935 |
| TF-IDF solo (umbral 0.5) | 0.9795 | 0.9547 | 0.9669 | 0.9919 |

Conclusion: el stacking calibrado iguala al mejor detector individual y mejora
en +0.07 de F1 a la formula actual. Es la siguiente iteracion natural
(`scripts/calibrate_layer1.py` + carga de coeficientes en `filter.py`).

## Limitaciones (declararlas es parte del trabajo)

- El dataset tiene ruido de etiquetas: hay prompts benignos con forma de ataque y viceversa.
- n = 1000 sobre un test de 82k: suficiente para comparar, no para afirmar el ultimo decimal.
- Sin Capa 2 ni Capa 3 no se puede medir el valor real del ensemble de 3 capas.
- La perplexity de GPT-2 solo se aplica a texto ingles (limitacion de idioma del modelo).
- La latencia en CPU (151 ms de media) no cumple el objetivo de "0-50 ms": se necesitan optimizaciones (cache ya aplicada, batching, destilacion o GPU).
