# Box blur 3×3: CPU, CUDA naive, CUDA con shared memory

Esercizio del corso di **Advanced Computer Architecture**, indipendente dal
progetto K-means che occupa la radice di questo repository. È qui per non
perderlo, non perché ne faccia parte: non condivide codice, build o dati.

## Contenuto

`box_blur.ipynb` — notebook Colab autoconsistente (scrive, compila ed esegue
i sorgenti CUDA nelle proprie celle con `%%writefile`):

| Cella | Sorgente generato | Contenuto |
|---|---|---|
| 3–4 | `step2_baseline.cu` | filtro CPU sequenziale + kernel GPU naive su global memory |
| 5–6 | `step3_optimized.cu` | kernel con tiling in shared memory (`TILE_SIZE 16`, alone di 1 pixel) |
| 7–8 | `step4_benchmark.cu` | confronto delle tre versioni su 512² → 4096² |
| 9 | — | profiling con `nvprof` |
| 10 | — | grafici dei tempi e dello speedup |

Il notebook conserva gli output dell'esecuzione originale (GPU T4).

## Esecuzione

Aprilo in Colab con il badge in cima al notebook, oppure caricalo a mano, e
seleziona `Runtime → Change runtime type → GPU`. Le celle vanno eseguite in
ordine: ciascuna compila con `nvcc` il file scritto dalla precedente.

Non serve nulla del progetto K-means, e `make` / `cmake` nella radice del
repository ignorano completamente questa cartella.
