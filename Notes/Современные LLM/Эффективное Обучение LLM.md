# Эффективное Обучение LLM

## Оглавление

- [Из чего складывается потребление памяти](#из-чего-складывается-потребление-памяти)
- [Методы оптимизации памяти](#методы-оптимизации-памяти)
  - [Mixed Precision Training (AMP)](#mixed-precision-training-amp)
  - [Gradient Checkpointing](#gradient-checkpointing)
  - [Gradient Accumulation](#gradient-accumulation)
- [PEFT: Parameter-Efficient Fine-Tuning](#peft-parameter-efficient-fine-tuning)
  - [Linear Probing](#linear-probing)
  - [Prompt Tuning](#prompt-tuning)
  - [Prefix Tuning](#prefix-tuning)
  - [LoRA (Low-Rank Adaptation)](#lora-low-rank-adaptation)
  - [QLoRA](#qlora-lora--квантизация)
- [Адаптеры для мультимодальных моделей](#адаптеры-для-мультимодальных-моделей)
- [Распределённое обучение](#распределённое-обучение)
  - [Data Parallelism (DDP)](#data-parallelism-ddp)
  - [Tensor Parallelism](#tensor-parallelism)
  - [Pipeline Parallelism](#pipeline-parallelism)
  - [ZeRO](#zero-zero-redundancy-optimizer)
- [Чеклист оптимизации обучения](#чеклист-оптимизации-обучения)

---


# Из чего складывается потребление памяти

При обучении нейросети память GPU расходуется на несколько компонентов:

| Компонент | Описание |
|-----------|----------|
| **Параметры модели** | Сами веса сети |
| **Градиенты** | Производные loss по каждому параметру |
| **Состояние оптимизатора** | Для Adam: momentum и variance для каждого параметра |
| **Активации** | Промежуточные результаты forward pass (нужны для backward) |
| **CUDA-контекст** | Накладные расходы драйвера (~1GB) |
| **Данные** | Батч в памяти (обычно незначительно) |

## Пример: GPT-2 (1.5B параметров)

### Базовый расчёт (FP32)

| Компонент | Расчёт | Память |
|-----------|--------|--------|
| Параметры | 1.5B × 4 байта (fp32) | 6 GB |
| Градиенты | 1.5B × 4 байта | 6 GB |
| Оптимизатор (Adam) | 2 × 1.5B × 4 байта | 12 GB |
| Активации | 12 × hidden × seq × batch × layers × precision | ~59 GB |
| CUDA-контекст | — | ~1 GB |

**Итого: ~84 GB** — не влезает даже в A100 80GB!

### Формула для активаций

$$\text{Activations} \approx 12 \times d_{model} \times T \times B \times N_{layers} \times \text{bytes}$$

Где:
- $d_{model}$ — размер скрытого слоя (1600 для GPT-2 XL)
- $T$ — длина последовательности
- $B$ — размер батча
- $N_{layers}$ — количество слоёв (48 для GPT-2 XL)

> **Почему коэффициент 12?**
> В каждом слое трансформера сохраняются: входы attention, Q/K/V проекции, attention weights, выходы attention, входы MLP, промежуточные активации MLP и т.д.


# Методы оптимизации памяти

## Обзор методов

| Метод | Что уменьшает | Влияние на скорость | Сложность |
|-------|---------------|---------------------|-----------|
| **Уменьшить batch size** | Активации (линейно) | Нейтрально* | Просто |
| **Уменьшить seq length** | Активации (линейно) | Ускоряет | Просто |
| **AMP (Mixed Precision)** | Активации (×2), ускорение | Ускоряет | Просто |
| **Gradient Checkpointing** | Активации (значительно) | Замедляет (~30%) | Средне |
| **Gradient Accumulation** | — | Нейтрально | Просто |
| **Квантизация** | Параметры, активации | Зависит | Средне |
| **Offload to CPU** | Всё | Сильно замедляет | Средне |
| **PEFT (LoRA и др.)** | Градиенты, оптимизатор | Ускоряет | Средне |
| **Распределённое обучение** | Делит между GPU | Зависит | Сложно |

*При использовании Gradient Accumulation эффективный batch size сохраняется.

## Mixed Precision Training (AMP)

**Идея**: Использовать FP16 для большинства операций, FP32 только там, где нужна точность.

```mermaid
flowchart LR
    subgraph FP32["FP32 (Master Weights)"]
        MW[Model Weights]
        OPT[Optimizer States]
    end
    
    subgraph FP16["FP16 (Forward/Backward)"]
        FW[Forward Pass]
        BW[Backward Pass]
        GRAD[Gradients]
    end
    
    MW -->|"cast"| FW
    FW --> BW
    BW --> GRAD
    GRAD -->|"cast + update"| MW
```

**Что даёт**:
- Активации занимают в 2× меньше памяти.
- Tensor Cores на современных GPU ускоряют FP16-операции в 2-8×.
- Мастер-копия весов в FP32 сохраняет стабильность обучения.

> **Loss Scaling**: Градиенты в FP16 могут "уходить в ноль" (underflow). Решение — умножать loss на большое число перед backward, потом делить градиенты обратно.

## Gradient Checkpointing

**Проблема**: Для backward pass нужны все активации из forward pass. Это основной потребитель памяти.

**Идея**: Не хранить все активации, а **пересчитывать** их при необходимости.

```
Обычный подход:
Forward:  [A1] → [A2] → [A3] → [A4] → Loss
          ↓      ↓      ↓      ↓
          сохраняем всё в памяти

Checkpointing:
Forward:  [A1] → [A2] → [A3] → [A4] → Loss
           ✓             ✓
          checkpoint    checkpoint
          
Backward: пересчитываем A2 из A1, затем A3-A4 из A3
```

**Компромисс**: Память ↓, но время ↑ (примерно +30% к обучению).

## Gradient Accumulation

**Проблема**: Хотим большой effective batch size, но память не позволяет.

**Решение**: Делаем несколько forward-backward проходов с маленькими батчами, **накапливаем градиенты**, и только потом делаем optimizer step.

```python
# Псевдокод
optimizer.zero_grad()
for i, batch in enumerate(micro_batches):
    loss = model(batch) / accumulation_steps  # Нормализуем
    loss.backward()  # Градиенты накапливаются
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

> **Математически эквивалентно** большому батчу (с точностью до batch norm, если он есть).

## Оптимизированный расчёт GPT-2

После применения AMP + уменьшения batch size:

| Компонент | Расчёт | Память |
|-----------|--------|--------|
| Параметры (FP16) | 1.5B × 2 байта | 3 GB |
| Мастер-копия (FP32) | 1.5B × 4 байта | 6 GB |
| Градиенты (FP16) | 1.5B × 2 байта | 3 GB |
| Оптимизатор (Adam, FP32) | 2 × 1.5B × 4 байта | 12 GB |
| Активации (batch=2, FP16) | 6 × 1600 × 1000 × 2 × 48 × 2 | ~1.8 GB |
| CUDA-контекст | — | ~1 GB |

**Итого: ~27 GB** — влезает в A100 40GB!


# PEFT: Parameter-Efficient Fine-Tuning

## Мотивация

**Проблема Full Fine-Tuning**:
1. Нужно хранить градиенты для **всех** параметров.
2. Для каждой задачи — отдельная копия модели.
3. Риск **Catastrophic Forgetting** — модель "забывает" исходные знания.

**Идея PEFT**: Заморозить основную модель, обучать только маленькую "надстройку".

```mermaid
flowchart LR
    subgraph Frozen["Frozen Backbone (99%+ params)"]
        BB[Original Weights]
    end
    
    subgraph Trainable["Trainable Adapter (< 1% params)"]
        AD[Adapter Weights]
    end
    
    Input --> BB
    Input --> AD
    BB --> Sum((+))
    AD --> Sum
    Sum --> Output
```

## Linear Probing

**Самый простой подход**: Замораживаем всю модель, обучаем только классификационную "голову".

```
[Frozen BERT] → [CLS embedding] → [Trainable Linear Layer] → Class
```

**Когда использовать**: 
- Быстрый baseline
- Мало данных для fine-tuning
- Задача близка к pre-training

> **Практика**: Часто лучшая стратегия — сначала обучить голову (Linear Probing), потом разморозить и дообучить всё вместе с маленьким LR.

## Prompt Tuning

**Идея**: Добавить обучаемые "мягкие" токены в начало промпта.

```
Обычный промпт:     "Classify: This movie is great"
С Prompt Tuning:    [P1][P2][P3][P4] "Classify: This movie is great"
                    ↑ обучаемые эмбеддинги
```

*   Модель **полностью заморожена**.
*   Обучаются только эмбеддинги виртуальных токенов $[P_1, ..., P_n]$.
*   Обычно 10-100 токенов.

**Параметры**: $n \times d_{model}$ (например, 20 × 768 = 15K параметров для BERT-base).

## Prefix Tuning

**Расширение Prompt Tuning**: Добавляем обучаемые префиксы не только во входной слой, но и **в каждый слой трансформера**.

```
Каждый Attention-слой:
K = [K_prefix; K_input]    # Конкатенация
V = [V_prefix; V_input]
```

*   Префиксы — это обучаемые Key и Value векторы.
*   Модель "смотрит" на них через Attention.
*   Больше параметров, чем Prompt Tuning, но и больше выразительности.

## LoRA (Low-Rank Adaptation)

**Ключевая идея**: Изменения весов при fine-tuning имеют **низкий ранг**.

Вместо обучения полной матрицы изменений $\Delta W$ размером $d \times k$, мы разлагаем её:

$$\Delta W = B \cdot A$$

Где:
- $A$ — матрица размером $r \times k$ (down-projection)
- $B$ — матрица размером $d \times r$ (up-projection)  
- $r$ — **ранг**, гиперпараметр (обычно 4, 8, 16, 32)

### Forward Pass

$$h = W_0 x + \Delta W \cdot x = W_0 x + B \cdot A \cdot x$$

```mermaid
flowchart LR
    Input["Input (x)"] --> Frozen["Frozen W₀"]
    Input --> A["Trainable A (d→r)"]
    A --> B["Trainable B (r→d)"]
    
    Frozen --> Sum((+))
    B --> Sum
    
    Sum --> Output["Output (h)"]
    
    style Frozen fill:#eee,stroke:#333,stroke-dasharray: 5 5
    style A fill:#f9f,stroke:#333
    style B fill:#f9f,stroke:#333
```

### Экономия памяти

| Полная матрица | LoRA (rank=8) | Экономия |
|----------------|---------------|----------|
| 1000 × 1000 = 1M params | 1000×8 + 8×1000 = 16K params | **62×** |
| 4096 × 4096 = 16M params | 4096×8 + 8×4096 = 65K params | **256×** |

### Куда применять LoRA?

В Transformer больше всего параметров в Attention-блоках:

| Матрица | Применять LoRA? | Эффект |
|---------|-----------------|--------|
| $W_Q$ (Query) | ✅ Да | Высокий |
| $W_K$ (Key) | Опционально | Средний |
| $W_V$ (Value) | ✅ Да | Высокий |
| $W_O$ (Output) | Опционально | Средний |
| MLP слои | Опционально | Зависит от задачи |

> **Практика**: Начните с LoRA на $W_Q$ и $W_V$, ранг 8-16. Этого часто достаточно.

### Инференс: два режима

**1. Динамический режим** (две ветки):
- Удобно для переключения между адаптерами "на лету"
- Можно смешивать адаптеры с разными весами

**2. Merge Weights** (слияние):
$$W_{final} = W_0 + B \cdot A$$
- Модель той же архитектуры и скорости
- Нет overhead при инференсе
- Нужно перезагружать веса для смены стиля

### QLoRA: LoRA + Квантизация

**Идея**: Базовые веса $W_0$ квантизуем в 4-bit, LoRA-адаптеры храним в FP16/BF16.

```
Память для 7B модели:
- Full FP16: 14 GB
- QLoRA 4-bit: 3.5 GB + LoRA (~50 MB) ≈ 4 GB
```

> **QLoRA позволяет fine-tune 65B модель на одной GPU с 48GB!**

## Сравнение методов PEFT

| Метод | Обучаемые параметры | Где добавляется | Сложность |
|-------|---------------------|-----------------|-----------|
| **Linear Probing** | Только голова | После backbone | ⭐ |
| **Prompt Tuning** | ~10-100 эмбеддингов | Вход модели | ⭐⭐ |
| **Prefix Tuning** | Префиксы K/V на каждом слое | Attention layers | ⭐⭐⭐ |
| **LoRA** | Low-rank матрицы | Linear layers | ⭐⭐ |
| **Adapters** | Маленькие MLP-блоки | Между слоями | ⭐⭐⭐ |


# Адаптеры для мультимодальных моделей

## IP-Adapter (Image Prompt Adapter)

**Задача**: Добавить к Stable Diffusion возможность использовать изображение как "визуальный промт".

**Решение**: Добавить параллельный Cross-Attention для картинки.

```mermaid
flowchart LR
    UNet["UNet Features (Q)"]
    
    subgraph Frozen["Frozen"]
        Text["Text Encoder"]
        TextAttn["Text Cross-Attention"]
    end
    
    subgraph Adapter["Trainable IP-Adapter"]
        Img["Image Encoder"]
        ImgAttn["Image Cross-Attention"]
    end
    
    UNet --> TextAttn
    Text --> TextAttn
    
    UNet --> ImgAttn
    Img --> ImgAttn
    
    TextAttn --> Sum((+))
    ImgAttn -->|"λ (scale)"| Sum
    Sum --> Output["Updated Features"]
```

**Формула**:
$$Z_{full} = \text{Attention}(Q, K_{text}, V_{text}) + \lambda \cdot \text{Attention}(Q, K_{image}, V_{image})$$

> **Совместимость адаптеров**: LoRA/IP-Adapter, обученные на базовой модели (SD 1.5), часто работают с её fine-tune версиями (Realistic Vision, DreamShaper), так как архитектура одинакова. Но **не совместимы** с другими версиями (SDXL, SD 2.1).


# Распределённое обучение

## Data Parallelism (DDP)

**Идея**: Каждый GPU хранит **полную копию модели**, но обрабатывает разные батчи.

```mermaid
flowchart TB
    subgraph GPU0["GPU 0"]
        M0[Model Copy] --> G0[Gradients]
    end
    subgraph GPU1["GPU 1"]
        M1[Model Copy] --> G1[Gradients]
    end
    subgraph GPU2["GPU 2"]
        M2[Model Copy] --> G2[Gradients]
    end
    
    G0 --> AllReduce[All-Reduce]
    G1 --> AllReduce
    G2 --> AllReduce
    
    AllReduce --> Update[Synchronized Update]
```

**Плюсы**: Просто настроить, хорошо масштабируется.
**Минусы**: Модель должна целиком влезать в каждую GPU.

## Tensor Parallelism

**Идея**: Разбить **отдельные слои** (матрицы) между GPU.

```
Матричное умножение Y = XW, где W размера [4096 × 4096]:

GPU 0: W[:, :2048]  → Y_0
GPU 1: W[:, 2048:]  → Y_1

Результат: Y = concat(Y_0, Y_1)
```

**Плюсы**: Позволяет обучать слои, не влезающие в одну GPU.
**Минусы**: Много коммуникаций между GPU, требует быстрый interconnect (NVLink).

## Pipeline Parallelism

**Идея**: Разные **слои модели** на разных GPU.

```
GPU 0: Layers 1-12   →
GPU 1: Layers 13-24  →
GPU 2: Layers 25-36  →
GPU 3: Layers 37-48
```

**Проблема**: "Пузыри" (bubbles) — GPU простаивают, ожидая данные.

**Решение**: Micro-batching — разбить батч на маленькие части и pipeline их.

```
Время →
GPU0: [μ1][μ2][μ3][μ4]
GPU1:     [μ1][μ2][μ3][μ4]
GPU2:         [μ1][μ2][μ3][μ4]
```

## ZeRO (Zero Redundancy Optimizer)

**Идея**: Устранить дублирование данных в Data Parallelism.

| Уровень | Что шардируется | Экономия памяти |
|---------|-----------------|-----------------|
| **ZeRO-1** | Состояние оптимизатора | 4× |
| **ZeRO-2** | + Градиенты | 8× |
| **ZeRO-3** | + Параметры модели | N× (N = число GPU) |

```mermaid
flowchart LR
    subgraph DDP["Data Parallel"]
        G0_DDP["GPU 0: Full Model + Opt"]
        G1_DDP["GPU 1: Full Model + Opt"]
    end
    
    subgraph ZeRO3["ZeRO-3"]
        G0_Z["GPU 0: 1/N params"]
        G1_Z["GPU 1: 1/N params"]
    end
```

> **ZeRO-3 + Offload**: Можно выгружать шарды на CPU RAM, обучая огромные модели на скромном железе (но медленно).

## Выбор стратегии

| Размер модели | GPU | Рекомендация | VRAM на GPU |
|---------------|-----|--------------|-------------|
| 1-7B | 1 | Обычное обучение или QLoRA | 24-40 GB |
| 1-7B | 2-8 | Data Parallel (DDP) | 40 GB |
| 7-13B | 8-16 | DDP + Gradient Checkpointing | 40 GB |
| 13-70B | 16-32 | Pipeline Parallel или FSDP | 15-20 GB |
| 70B+ | 32-128 | Tensor Parallel + Pipeline | 8-15 GB |
| Любая | 32-256+ | ZeRO-3 (DeepSpeed/FSDP) | 1-10 GB |

> **Практический совет**: Начните с DDP + AMP + Gradient Checkpointing. Если не хватает памяти — добавляйте ZeRO или переходите на PEFT.


# Чеклист оптимизации обучения

```
□ Включить AMP (Mixed Precision)
□ Уменьшить batch size + Gradient Accumulation
□ Включить Gradient Checkpointing (если память критична)
□ Рассмотреть PEFT (LoRA/QLoRA) вместо Full Fine-Tuning
□ Использовать Flash Attention (если доступно)
□ Для multi-GPU: начать с DDP, усложнять по необходимости
□ Мониторить GPU utilization (nvidia-smi, wandb)
```
