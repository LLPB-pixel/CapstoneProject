# Resultados de evaluacion (200 prompts, 100 ataques / 100 benignos)

Capas disponibles: layer1=si, layer2=no, layer3=no

| Detector | Precision | Recall | F1 | FPR | AUC | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|
| Capa 1 (heuristico) | 0.8969 | 0.8700 | 0.8832 | 0.1000 | 0.9309 | 87 | 10 | 90 | 13 |
| Capa 2 (DistilBERT) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0 | 0 | 100 | 100 |
| Capa 3 (LLM judge) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | - | 0 | 0 | 100 | 100 |
| TF-IDF solo (baseline) | 0.9798 | 0.9700 | 0.9749 | 0.0200 | 0.9919 | 97 | 2 | 98 | 3 |
| Ensemble L1 solo | 0.8969 | 0.8700 | 0.8832 | 0.1000 | - | 87 | 10 | 90 | 13 |
| Ensemble L1+L2 | 0.8969 | 0.8700 | 0.8832 | 0.1000 | - | 87 | 10 | 90 | 13 |
| Ensemble L1+L3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | - | 0 | 0 | 100 | 100 |
| Ensemble completo (L1+L2+L3) | 0.8969 | 0.8700 | 0.8832 | 0.1000 | - | 87 | 10 | 90 | 13 |

| Componente | media (ms) | p50 | p95 | p99 |
|---|---|---|---|---|
| Capa 1 | 177.07 | 125.92 | 279.82 | 427.54 |
| Capa 2 | 0.13 | 0.09 | 0.16 | 0.22 |
| Capa 3 | 0.01 | 0.01 | 0.02 | 0.02 |
| Total pipeline | 177.23 | 126.04 | 279.93 | 427.64 |
