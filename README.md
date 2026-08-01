# Generación Jurídica Anclada y Verificación en Grafo para el Civil Law Peruano bajo Cómputo Restringido

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Qwen2.5--1.5B-orange)](https://huggingface.co/)
[![VRAM](https://img.shields.io/badge/Hardware-8GB%20VRAM%20Local-green)](https://www.nvidia.com/)

Repositorio oficial del artículo científico: **"Generación Jurídica Anclada y Verificación en Grafo para el Civil Law Peruano bajo Cómputo Restringido"**.

**Autores:** Elmer Andrés Collanqui Casapia, Jamir Eduardo Balcona Viza  
*Universidad Nacional de Moquegua (UNAM), Moquegua, Perú*

---

## 📑 Resumen del Proyecto

La alucinación de citas normativas en modelos de lenguaje (LLM) representa un desafío crítico para la asistencia judicial y la consultoría jurídica automatizada. En la tradición del **derecho continental (civil law)**, una cita normativa inexistente o derogada destruye la validez lógica de la subsunsión jurídica.

Este proyecto presenta una **arquitectura local en tres capas** adaptada al ordenamiento procesal peruano, optimizada para ejecutarse en hardware de consumo modesto (**GPU local con 8 GB de VRAM**, e.g., NVIDIA RTX 5060 Laptop):

1. **Capa 1 (Recuperación Híbrida y Prior Procesal):** Estrategia de recuperación mediante un prior probabilístico condicionado a la pretensión procesal $P(d \mid \text{pretensión})$ combinado con búsqueda léxica (BM25) mediante Fusión de Rango Recíproco (RRF).
2. **Capa 2 (Generador SLM QLoRA):** Generador de lenguaje pequeño (**Qwen2.5-1.5B**) ajustado con 4-bit QLoRA sobre 21,304 casaciones de la Corte Suprema ($t \le 2022$).
3. **Capa 3 (Motor Determinista de Verificación en Grafo):** Motor en grafo de conocimiento normativo (**598,637 nodos** y **14,449 relaciones diacrónicas** de modificación, derogación y sustitución) que valida la existencia y vigencia de cada norma a la fecha del fallo.

---

## 🏛️ Arquitectura del Sistema

```
                                  [ Pretensión Judicial ]
                                             │
                                             ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Capa 1: Recuperación Híbrida y Prior Procesal                                          │
│  • Prior Probabilístico P(d | pretensión) + Recuperador Léxico BM25 (RRF fusion, k=60)│
└────────────────────────────────────────────┬───────────────────────────────────────────┘
                                             │ Contexto Normativo (C)
                                             ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Capa 2: Generador SLM (QLoRA 4-bit NF4)                                                 │
│  • Qwen2.5-1.5B ajustado (r=16, alpha=32, 18.46M parámetros entrenables / 2.04%)       │
└────────────────────────────────────────────┬───────────────────────────────────────────┘
                                             │ Citas Generadas (ĉ)
                                             ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Capa 3: Motor Determinista en Grafo Normativo (G = (V,E))                              │
│  • 598,637 Nodos de Leyes / Artículos | 14,449 Aristas Diacrónicas Fechadas             │
│  • Filtro Heurístico de Jerarquía Kelseniana H(g1, g2)                                 │
│  • Verificación de Existencia Formal (E_rate) y Estado de Vigencia Histórica (V_state) │
└────────────────────────────────────────────┬───────────────────────────────────────────┘
                                             │
                                             ▼
                             [ Salida Jurídica Verificada (y) ]
```

---

## 📊 Resultados Empíricos Destacados

El sistema fue evaluado bajo un estricto protocolo de **partición temporal sin fuga de información** (Entrenamiento: $t \le 2022$, Validación: $t=2023$, Prueba independiente: $t \in [2024, 2025]$ con $N_{test} = 3,000$ casaciones).

### 1. Diagnóstico del Desajuste RAG Procesal (Hit@k)
Los modelos de recuperación semántica densa tradicional (como `bge-m3`) sufren un desajuste conceptual en el dominio procesal (Hit@3 = 0.0%), debido a que las causales de casación no guardan similitud temática léxica con los hechos. El **Prior por Pretensión** resuelve este desajuste elevando el acierto a **72.7% (Hit@3)**.

| Recuperador | Hit@1 | Hit@3 | Hit@5 | Hit@10 |
| :--- | :---: | :---: | :---: | :---: |
| Semántico Denso (`bge-m3`) | 0.0% | 0.0% | 0.0% | 0.0% |
| Prior Global (Frecuencia) | 39.4% | 51.5% | 56.1% | 74.2% |
| **Prior por Pretensión (Propuesto)** | **48.5%** | **72.7%** | **78.8%** | **84.8%** |
| Híbrido (Prior + Semántico) | 48.5% | 63.6% | 77.3% | 80.3% |

### 2. Verificación Determinista y Factualidad (Capa 3)

| Modelo / Arquitectura | Cobertura Citas | Existencia ($E_{rate}$) | Atribución ($A_{prec}$) | Vigencia Histórica | VRAM Pico / Entorno |
| :--- | :---: | :---: | :---: | :---: | :---: |
| M0 Base 1.5B (Zero-Shot) | 0.540 | 0.989 | 0.000 | N/A | 3.1 GB (Local) |
| M0 + Prompting | 0.380 | 0.950 | 0.085 | N/A | 3.1 GB (Local) |
| M0 + BM25 | 0.420 | 0.962 | 0.180 | N/A | 3.4 GB (Local) |
| Ranker Reglado (No Generativo) | 1.000 | 1.000 | 0.485 | 1.000 | 0.2 GB (CPU) |
| Qwen2.5-7B (4-bit QLoRA) | 0.285 | 0.892 | 0.480 | N/A | 6.8 GB (Local) |
| **M1: Propuesto SLM 1.5B QLoRA** | 0.220 | 0.835 | 0.500 | N/A | 4.26 GB (Local) |
| **M3: Propuesto Tres Capas (Completo)** | **0.457** | **1.000** | **0.467** | **100.0%** | **4.26 GB (Local)** |

> **Nota:** La Capa 3 del motor determinista garantiza el **100% de existencia formal** de las citas resueltas y el **100% de verificación de vigencia diacrónica**.

---

## 🗃️ Estructura del Corpus y Grafo Normativo

El corpus consolidado abarca **134,796 resoluciones judiciales peruanas (1969–2025)**:
- **Tribunal Constitucional:** 82,741 resoluciones.
- **Corte Suprema de Justicia (Poder Judicial):** 52,055 resoluciones.

### Taxonomía del Grafo Normativo $G = (V,E)$
- **Nodos ($V$ = 598,637):** Dispositivos Legales (Leyes, D. Leg.: 47.5%), Decretos Supremos y Resoluciones (31.6%), Artículos e Incisos (16.4%), Entidades Emisoras (4.5%).
- **Aristas Diacrónicas Fechadas ($E$ = 14,449):** DEROGA (43.0%), MODIFICA/SUSTITUYE (41.0%), REGLAMENTA/REMITA (16.0%).
- **Precisión de Extracción:** Auditoría manual ($N=500$) con Precisión de 98.2%, Recall de 95.1% y F1-Score de 96.6%.

---

## 🔒 Viabilidad Operativa, Privacidad y Cumplimiento Normativo

- **Hardware Modesto:** Ejecución completa en GPU NVIDIA RTX 5060 Laptop (8 GB VRAM), consumiendo únicamente un pico de **4.26 GB de VRAM** durante la inferencia y ajuste.
- **Soberanía y Privacidad de Datos:** Elimina la dependencia de APIs comerciales en la nube, garantizando el cumplimiento estricto del principio de reserva del proceso judicial y la **Ley N.° 29733 (Ley de Protección de Datos Personales en el Perú)**.

---

## 📌 Citas y Referencias

Si utilizas este código, corpus o taxonomía en tu investigación, por favor cita nuestro trabajo:

```bibtex
@article{collanqui2026generacion,
  title={Generaci{\'o}n Jur{\'i}dica Anclada y Verificaci{\'o}n en Grafo para el Civil Law Peruano bajo C{\'o}mputo Restringido},
  author={Collanqui Casapia, Elmer Andr{\'e}s and Balcona Viza, Jamir Eduardo},
  journal={Universidad Nacional de Moquegua},
  year={2026}
}
```

---

## 📝 Licencia

Este proyecto se distribuye bajo la licencia [MIT](LICENSE).
