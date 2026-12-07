# Resultados de evaluacion (1000 prompts, 500 ataques / 500 benignos)

Capas disponibles: layer1=si, layer2=no, layer3=no

| Detector | Precision | Recall | F1 | FPR | AUC | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|
| Capa 1 (heuristico) | 0.8929 | 0.8500 | 0.8709 | 0.1020 | 0.9378 | 425 | 51 | 449 | 75 |
| Capa 2 (DistilBERT) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0 | 0 | 500 | 500 |
| Capa 3 (LLM judge) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | - | 0 | 0 | 500 | 500 |
| TF-IDF solo (baseline) | 0.9796 | 0.9600 | 0.9697 | 0.0200 | 0.9944 | 480 | 10 | 490 | 20 |
| Ensemble L1 solo | 0.8929 | 0.8500 | 0.8709 | 0.1020 | - | 425 | 51 | 449 | 75 |
| Ensemble L1+L2 | 0.8929 | 0.8500 | 0.8709 | 0.1020 | - | 425 | 51 | 449 | 75 |
| Ensemble L1+L3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | - | 0 | 0 | 500 | 500 |
| Ensemble completo (L1+L2+L3) | 0.8929 | 0.8500 | 0.8709 | 0.1020 | - | 425 | 51 | 449 | 75 |

| Componente | media (ms) | p50 | p95 | p99 |
|---|---|---|---|---|
| Capa 1 | 173.76 | 133.53 | 382.37 | 926.46 |
| Capa 2 | 0.02 | 0.01 | 0.02 | 0.03 |
| Capa 3 | 0.01 | 0.01 | 0.02 | 0.03 |
| Total pipeline | 173.8 | 133.57 | 382.41 | 926.48 |
