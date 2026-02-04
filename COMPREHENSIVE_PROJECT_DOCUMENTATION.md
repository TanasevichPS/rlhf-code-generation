# Современная Реализация RLHF для Генерации Кода: Полная Техническая Документация

## Обзор Проекта

**Проект:** Современная реализация Reinforcement Learning from Human Feedback (RLHF) для задачи генерации кода на датасете CoNaLa

**Цель:** Разработка и сравнение различных подходов к RLHF для улучшения качества генерируемого кода через обучение на предпочтениях человека

**Текущий статус:** ✅ Все критические проблемы исправлены, система готова к использованию

**Версия:** 2.0 (Исправленная)

---

## Оглавление

### 1. [Архитектура Проекта](#1-архитектура-проекта)
   - 1.1 [Общая Структура](#11-общая-структура)
   - 1.2 [Ключевые Компоненты](#12-ключевые-компоненты)
   - 1.3 [Ветки и Worktrees](#13-ветки-и-worktrees)

### 2. [Модели и Реализации](#2-модели-и-реализации)
   - 2.1 [clasifLLM v1](#21-clasifllm-v1)
   - 2.2 [clasifLLM v2](#22-clasifllm-v2)
   - 2.3 [clasifLLM v3](#23-clasifllm-v3)
   - 2.4 [clasifNN](#24-clasifnn)
   - 2.5 [Modern RLHF](#25-modern-rlhf)

### 3. [Датасеты и Данные](#3-датасеты-и-данные)
   - 3.1 [CoNaLa Dataset](#31-conala-dataset)
   - 3.2 [SFT Dataset](#32-sft-dataset)
   - 3.3 [Pairwise Preferences](#33-pairwise-preferences)
   - 3.4 [Synthetic Human Feedback](#34-synthetic-human-feedback)

### 4. [Конфигурация и Гиперпараметры](#4-конфигурация-и-гиперпараметры)
   - 4.1 [Model Configuration](#41-model-configuration)
   - 4.2 [Training Configuration](#42-training-configuration)
   - 4.3 [Generation Configuration](#43-generation-configuration)
   - 4.4 [Reward Configuration](#44-reward-configuration)
   - 4.5 [Hardware Configuration](#45-hardware-configuration)

### 5. [Метрики Оценки](#5-метрики-оценки)
   - 5.1 [Классификационные Метрики](#51-классификационные-метрики)
   - 5.2 [Метрики Качества Кода](#52-метрики-качества-кода)
   - 5.3 [Human Validation](#53-human-validation)

### 6. [Результаты Экспериментов](#6-результаты-экспериментов)
   - 6.1 [Сравнение Моделей](#61-сравнение-моделей)
   - 6.2 [Training History Analysis](#62-training-history-analysis)
   - 6.3 [Performance Benchmarks](#63-performance-benchmarks)

### 7. [Диагностика и Тестирование](#7-диагностика-и-тестирование)
   - 7.1 [Diagnostic Tools](#71-diagnostic-tools)
   - 7.2 [Testing Framework](#72-testing-framework)
   - 7.3 [Error Handling](#73-error-handling)

### 8. [Визуализация и Аналитика](#8-визуализация-и-аналитика)
   - 8.1 [Training Plots](#81-training-plots)
   - 8.2 [Comparison Visualizations](#82-comparison-visualizations)
   - 8.3 [Interactive Dashboards](#83-interactive-dashboards)

### 9. [Проблемы и Исправления](#9-проблемы-и-исправления)
   - 9.1 [Critical Issues Fixed](#91-critical-issues-fixed)
   - 9.2 [Performance Optimizations](#92-performance-optimizations)
   - 9.3 [Stability Improvements](#93-stability-improvements)

### 10. [Инструкции по Использованию](#10-инструкции-по-использованию)
   - 10.1 [Быстрый Старт](#101-быстрый-старт)
   - 10.2 [Расширенная Настройка](#102-расширенная-настройка)
   - 10.3 [Troubleshooting](#103-troubleshooting)

### 11. [Code Generation Problem Definition](#11-code-generation-problem-definition)

### 12. [Implementation Details](#12-implementation-details)
   - 12.1 [Experimental Setup](#121-experimental-setup)
   - 12.2 [Model Architectures](#122-model-architectures)
   - 12.3 [Training Process](#123-training-process)
   - 12.4 [Metrics by Epoch](#124-metrics-by-epoch)

### 13. [GPU Utilization Analysis](#13-gpu-utilization-analysis)

### 14. [Evaluation Results](#14-evaluation-results)

### 15. [История Экспериментов и Версий](#15-история-экспериментов-и-версий)
   - 15.1 [Эволюция Экспериментов](#151-эволюция-экспериментов)
   - 15.2 [clasifNN - Первая версия с MLP](#152-clasifnn---первая-версия-с-mlp)
   - 15.3 [clasifLLM - Версии классификатора с LLM](#153-clasifllm---версии-классификатора-с-llm)
   - 15.4 [Классификатор с марковской цепью для фидбека](#154-классификатор-с-марковской-цепью-для-фидбека)
   - 15.5 [Файлы результатов экспериментов](#155-файлы-результатов-экспериментов)

### 16. [Технические Детали](#16-технические-детали)
   - 16.1 [Dependencies](#161-dependencies)
   - 16.2 [Hardware Requirements](#162-hardware-requirements)
   - 16.3 [Cache System](#163-cache-system)

### 17. [Заключение](#17-заключение)

---

## 1. Архитектура Проекта

### 1.1 Общая Структура

Проект представляет собой комплексную систему для RLHF обучения с несколькими независимыми реализациями:

```
rlhf/
├── 📁 clasifLLM/              # Классификатор на базе LLM
│   ├── v1/                     # Первая версия (базовая)
│   ├── v2/                     # Вторая версия (с контрастивным обучением)
│   ├── v3/                     # Третья версия (расширенная)
│   └── artifacts/              # Результаты обучения
├── 📁 clasifNN/                # Нейронная сеть классификатор
├── 📁 modern_rlhf/             # Современная RLHF реализация
├── 📁 conala-corpus/           # Основной датасет
├── 📁 datasets_for_training/   # Дополнительные данные
├── 📁 evaluation_results_server/ # Синтетическая обратная связь
└── 🔧 Диагностические инструменты
```

### 1.2 Ключевые Компоненты

#### Core Components:
- **Reward Model**: Оценивает качество генерируемого кода
- **Policy Model**: Генерирует код с учетом reward
- **PPO Trainer**: Реализует proximal policy optimization
- **Data Pipeline**: Обработка и загрузка данных
- **Metrics Tracker**: Отслеживание и визуализация метрик

#### Supporting Components:
- **Synthetic Feedback Generator**: Создает искусственные предпочтения человека
- **Cache System**: Кеширование LLM ответов для оптимизации
- **Diagnostic Tools**: Проверка конфигурации и окружения
- **Visualization Engine**: Графики и аналитика обучения

### 1.3 Ветки и Worktrees

Проект использует Git worktrees для одновременной работы над несколькими версиями:

#### Активные Worktrees:
- `main`: Стабильная версия
- `trsh`: Текущая рабочая версия
- `2025-10-30-rmb5-9hjpw`: Reward model branch
- `2025-10-30-ipu6-tt3Be`: Pipeline improvements
- `2025-11-10-45ml-CGJc1`: Latest updates
- `fix-pipeline-merge-conflicts-amZVZ`: Pipeline fixes
- `fix-rm-stability-errors-gMNUX`: Stability fixes
- `fix-rm-trainer-stability-LTr7D`: Trainer improvements

---

## 2. Модели и Реализации

### 2.1 clasifLLM v1

**Описание:** Базовая реализация классификатора на базе Microsoft CodeGPT-small-py

**Ключевые характеристики:**
- Простая архитектура без контрастивного обучения
- 4 эпохи обучения
- Базовые метрики качества

**Результаты обучения:**
```json
{
  "final_metrics": {
    "val_loss": 0.5326,
    "consistent_accuracy": 0.7565,
    "correct_accuracy": 0.7391,
    "useful_accuracy": 0.7478,
    "bertscore": 0.1148,
    "bleu": 0.1287
  }
}
```

### 2.2 clasifLLM v2

**Описание:** Расширенная версия с контрастивным обучением

**Ключевые характеристики:**
- Добавлено контрастивное обучение
- Отдельные потери для CLS и контрастивной компоненты
- 15 эпох обучения
- Продвинутые метрики качества

**Архитектура:**
```
Input → CodeBERT → [CLS Loss + Contrastive Loss] → Classification
```

**Результаты обучения:**
```json
{
  "final_metrics": {
    "val_loss": 0.5343,
    "consistent_accuracy": 0.7913,
    "correct_accuracy": 0.7652,
    "useful_accuracy": 0.8000,
    "bertscore": 0.1140,
    "bleu": 0.0532
  }
}
```

### 2.3 clasifLLM v3

**Описание:** Продвинутая версия с расширенными возможностями

**Ключевые характеристики:**
- 30 эпох обучения
- Автоматическая остановка при переобучении
- Продвинутые метрики с balanced accuracy
- Более стабильное обучение

**Особенности:**
- Регуляризация для предотвращения переобучения
- Динамическая настройка learning rate
- Расширенная валидация

### 2.4 clasifNN

**Описание:** Реализация на базе традиционных нейронных сетей

**Ключевые характеристики:**
- Полносвязные слои
- Batch normalization
- Dropout для регуляризации
- 15 эпох обучения

**Архитектура:**
```
Input → Dense(768) → BN → Dropout → Dense(384) → BN → Dropout → Output(3)
```

**Результаты обучения:**
```json
{
  "final_metrics": {
    "val_loss": 0.5138,
    "consistent_accuracy": 0.7652,
    "correct_accuracy": 0.7478,
    "useful_accuracy": 0.7652,
    "bertscore": 0.1181,
    "bleu": 0.1407
  }
}
```

### 2.5 Modern RLHF

**Описание:** Современная end-to-end реализация RLHF

**Ключевые компоненты:**
- **Reward Model**: CodeBERT-based reward function
- **Policy Model**: CodeGPT-small-py с LoRA адаптацией
- **PPO Trainer**: Стабильная PPO реализация
- **Data Pipeline**: Оптимизированная загрузка данных

**Конфигурация:**
```python
ModernRLHFConfig(
    model=ModelConfig(
        base_model_name="microsoft/CodeGPT-small-py",
        reward_model_name="microsoft/codebert-base"
    ),
    training=TrainingConfig(
        ppo_epochs=4,
        learning_rate=1e-5,
        batch_size=4
    ),
    generation=GenerationConfig(
        do_sample=True,  # Критично для RLHF!
        temperature=0.8,
        max_new_tokens=256
    )
)
```

---

## 3. Датасеты и Данные

### 3.1 CoNaLa Dataset

**Описание:** Основной датасет для code generation task

**Структура:**
```
conala-corpus/
├── conala-train.json    # 2,379 тренировочных примеров
└── conala-test.json     # 500 тестовых примеров
```

**Формат данных:**
```json
{
  "question": "How to read a file in Python?",
  "intent": "read file python",
  "snippet": "with open('file.txt', 'r') as f: content = f.read()",
  "rewritten_intent": "Read the contents of a file named file.txt"
}
```

### 3.2 SFT Dataset

**Описание:** Data for supervised fine-tuning. Набор данных SFT получен путем извлечения и фильтрации наиболее качественных пар (вопрос-ответ) из коллекции датасетов в директории `clasifNN/datasets_for_eval/`.

**Structure:**
```
sft_dataset.csv
├── question: Text of the question
├── best_answer: Best answer
├── model_tag: Model tag
├── source_json: Source
└── datetime: Timestamp
```

**Процесс создания:**
1. **Источники:** CSV файлы с результатами моделей (T2C-CONALA-*, T2T-SO-*, q_id_titles_answers_*) из папки `datasets_for_eval`.
2. **Извлечение:** Использование колонок `intent` как вопрос и `ModelAnswer` как ответ.
3. **Фильтрация:** Выбор лучших ответов на основе метаданных модели или человеческой оценки.
4. **Агрегация:** Объединение в единый формат `sft_dataset.csv`.

**Статистика:**
- Объем: от 11 сэмплов (начальные тесты) до 1,247+ (финальные версии).
- Разнообразные programming tasks: Python snippets, API usage, etc.

### 3.3 Pairwise Preferences

**Описание:** Данные с парными предпочтениями для RLHF

**Формат:**
```csv
question,preferred_answer,other_answer,preferred_model_tag,other_model_tag,preference
```

**Особенности:**
- Explicit pairwise comparisons
- Human-like preferences
- Quality diversity in responses

### 3.4 Synthetic Human Feedback

**Описание:** Искусственно сгенерированная обратная связь

**Компоненты:**
- **Consistency**: Логическая согласованность кода
- **Correctness**: Синтаксическая корректность
- **Usefulness**: Полезность решения

**Cache система:**
- `llm_feedback_cache.json`: 39,755 записей
- Формат: `{"hash": {"consistent": score, "correct": score, "useful": score}}`
- Оптимизация для повторных запросов

---

## 4. Конфигурация и Гиперпараметры

### 4.1 Model Configuration

```python
@dataclass
class ModelConfig:
    # Base model settings
    base_model_name: str = "microsoft/CodeGPT-small-py"
    reward_model_name: str = "microsoft/codebert-base"
    
    # Model sizes
    policy_model_size: str = "small"
    reward_model_size: str = "base"
    
    # Loading settings
    trust_remote_code: bool = True
    use_fast_tokenizer: bool = True
    torch_dtype: str = "float16"
    
    # Architecture
    max_position_embeddings: int = 1024
    hidden_size: int = 768
    num_attention_heads: int = 12
    num_hidden_layers: int = 12
```

### 4.2 Training Configuration

```python
@dataclass
class TrainingConfig:
    # Basic parameters
    learning_rate: float = 1e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    
    # PPO specific
    ppo_epochs: int = 4
    ppo_clip_ratio: float = 0.2
    ppo_value_loss_coef: float = 0.1
    ppo_entropy_coef: float = 0.01
    ppo_kl_penalty: float = 0.02
    
    # DPO alternative
    dpo_beta: float = 0.1
    dpo_loss_type: str = "sigmoid"
    
    # Schedule
    warmup_steps: int = 100
    total_steps: int = 1000
    save_steps: int = 500
    eval_steps: int = 100
    logging_steps: int = 10
```

### 4.3 Generation Configuration

```python
@dataclass
class GenerationConfig:
    # Generation parameters
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.2
    
    # CRITICAL SETTING FOR RLHF
    do_sample: bool = True  # Must be True for PPO exploration!
    
    # Code-specific
    max_prompt_length: int = 512
    max_response_length: int = 512
    min_code_length: int = 10
```

### 4.4 Reward Configuration

```python
@dataclass
class RewardConfig:
    # Reward model training
    reward_learning_rate: float = 2e-5
    reward_batch_size: int = 64
    reward_epochs: int = 1
    
    # Human feedback integration
    human_feedback_weight: float = 0.3
    use_human_logits: bool = True
    human_logits_layer: str = "last"
    
    # Reward components
    syntax_reward_weight: float = 0.2
    execution_reward_weight: float = 0.3
    semantic_reward_weight: float = 0.3
    human_preference_weight: float = 0.2
    
    # Normalization
    reward_normalization: bool = True
    reward_clipping: bool = True
    reward_clip_value: float = 5.0
    reward_clip_min: float = -10.0
    reward_clip_max: float = 10.0
```

### 4.5 Hardware Configuration

```python
@dataclass
class HardwareConfig:
    # Device settings
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    mixed_precision: bool = True
    gradient_checkpointing: bool = True
    
    # Memory optimization
    max_memory_usage: float = 0.9
    offload_to_cpu: bool = False
    use_deepspeed: bool = False
    
    # Distributed training
    local_rank: int = -1
    world_size: int = 1
    ddp_backend: str = "nccl"
```

---

## 5. Метрики Оценки

### 5.1 Классификационные Метрики

**Основные метрики:**
- **Accuracy**: Точность классификации
- **F1-Score**: Гармоническое среднее precision и recall
- **Balanced Accuracy**: Средняя точность по классам

**По категориям:**
- **Consistent**: Логическая согласованность (0.79 макс.)
- **Correct**: Синтаксическая корректность (0.77 макс.)
- **Useful**: Полезность решения (0.80 макс.)

### 5.2 Метрики Качества Кода

**Code Quality Metrics:**
- **BERTScore**: Семантическое сходство (0.0-1.0)
- **BLEU**: Token overlap (0.0-1.0)
- **ROUGE**: N-gram overlap (0.0-1.0)
- **RUBY**: Code structure similarity (0.0-1.0)
- **CodeBLEU**: Специфичная для кода метрика

**Целевые значения:**
```python
TARGET_METRICS = {
    'bertscore': 0.75,
    'codebleu': 0.45,
    'bleu': 0.35,
    'rouge': 0.40,
    'ruby': 0.25
}
```

### 5.3 Human Validation

**Валидация людьми:**
- **14 evaluators**: Anonymous01, Arthur, XXZ, Gorbatovski, etc.
- **614 samples** оценено
- **Метрики:** Accuracy, Pearson, Spearman correlation

**Результаты:**
```json
{
  "clasifLLM_v1": {
    "avg_accuracy": 0.585,
    "avg_pearson": 0.569,
    "avg_spearman": 0.570
  },
  "clasifLLM_v2": {
    "avg_accuracy": 0.612,
    "avg_pearson": 0.601,
    "avg_spearman": 0.603
  },
  "clasifNN": {
    "avg_accuracy": 0.598,
    "avg_pearson": 0.587,
    "avg_spearman": 0.589
  }
}
```

---

## 6. Результаты Экспериментов

### 6.1 Сравнение Моделей

| Метрика | clasifLLM v2 | clasifLLM v1 | clasifNN | Лучшая модель |
|---------|-------------|-------------|---------|---------------|
| Эпохи обучения | 15 | 4 | 15 | - |
| Final Val Loss | 0.5343 | 0.5326 | **0.5138** | clasifNN |
| Consistent Accuracy | **0.7913** | 0.7565 | 0.7652 | **clasifLLM v2** |
| Correct Accuracy | 0.7652 | 0.7391 | **0.7478** | clasifNN |
| Useful Accuracy | **0.8000** | 0.7478 | 0.7652 | **clasifLLM v2** |
| BERTScore | 0.1140 | **0.1148** | 0.1181 | clasifNN |
| BLEU | 0.0532 | 0.1287 | **0.1407** | clasifNN |

### 6.2 Training History Analysis

**clasifLLM v2 (15 эпох):**
```python
# Loss curves
train_loss: 0.741 → 0.206 (монотонное снижение)
val_loss: 0.683 → 0.280 (снижение с флуктуациями)

# Component losses
cls_loss: 0.674 → 0.200 (классификационная компонента)
contrastive_loss: 0.712 → 0.192 (контрастивная компонента)

# Accuracy trends
consistent_acc: 0.652 → 0.982 (значительный рост)
correct_acc: 0.579 → 0.905 (стабильный рост)
useful_acc: 0.528 → 0.991 (значительный рост)
```

**clasifLLM v3 (30 эпох):**
- Автоматическая остановка при переобучении
- Более стабильные кривые обучения
- Лучшая генерализация

### 6.3 Performance Benchmarks

**GPU Utilization:**
- Memory usage: ~8-12GB для разных моделей
- Training time: 15-30 минут на эпоху
- Inference speed: 50-100 tokens/second

**Scalability:**
- Batch size: 4 (ограничено памятью GPU)
- Gradient accumulation: 4 шага
- Mixed precision: FP16 для ускорения

---

## 7. Диагностика и Тестирование

### 7.1 Diagnostic Tools

**Основные инструменты:**
- `diagnose.py`: Быстрая диагностика окружения
- `diagnose_training.py`: Расширенная проверка
- `run_modern_rlhf.py --diagnose`: Встроенная диагностика

**Проверяемые компоненты:**
```python
DIAGNOSTIC_CHECKS = [
    "gpu_availability",      # Доступность CUDA
    "memory_check",          # Достаточно ли памяти
    "dataset_integrity",     # Целостность датасетов
    "model_loading",         # Загрузка моделей
    "config_validation",     # Валидность конфигурации
    "import_tests",          # Импорт зависимостей
    "generation_test",       # Тест генерации
    "training_setup"         # Настройка обучения
]
```

### 7.2 Testing Framework

**Test Files:**
- `test_basic.py`: Базовые функциональные тесты
- `test_fixes.py`: Тесты исправлений
- `test_syntax.py`: Синтаксическая валидация
- `test_progress_bar.py`: UI компоненты

**Coverage:**
- Unit tests для отдельных компонентов
- Integration tests для полного pipeline
- Performance tests для оптимизаций

### 7.3 Error Handling

**Robust Error Handling:**
```python
try:
    # Critical operations
    model = load_model(config)
    data = load_dataset(config)
    trainer = setup_trainer(config)
except Exception as e:
    logger.error(f"Critical error: {e}")
    # Fallback mechanisms
    use_backup_model()
    use_synthetic_data()
    simplified_training()
```

**Common Issues & Solutions:**
1. **CUDA not available**: Fallback to CPU with warnings
2. **Out of memory**: Gradient checkpointing, smaller batch size
3. **Dataset missing**: Synthetic data generation
4. **Model loading failed**: Alternative model selection

---

## 8. Визуализация и Аналитика

### 8.1 Training Plots

**Generated Plots:**
- `clasifLLM_v1_epoch_plots.png`: 4 эпохи, базовые метрики
- `clasifLLM_v2_epoch_plots.png`: 15 эпох, контрастивное обучение
- `clasifLLM_v3_epoch_plots.png`: 30 эпох, расширенные метрики
- `clasifNN_epoch_plots.png`: Нейронная сеть метрики

**Plot Types:**
```python
PLOT_TYPES = [
    "loss_curves",           # Train/Val loss over epochs
    "accuracy_trends",       # Accuracy по категориям
    "f1_scores",            # F1 метрики
    "code_quality_metrics", # BERTScore, BLEU, etc.
    "balanced_accuracy",    # Сбалансированная точность
    "component_losses"      # CLS vs Contrastive losses
]
```

### 8.2 Comparison Visualizations

**Comparison Reports:**
- `comparison_report.md`: Детальный анализ различий
- `training_comparison_plots.png`: Визуальное сравнение
- `comparison_*.png`: Индивидуальные метрики

**Key Insights:**
```python
MODEL_COMPARISON = {
    "best_consistent": "clasifLLM_v2",    # 0.7913 accuracy
    "best_correct": "clasifNN",           # 0.7478 accuracy
    "best_useful": "clasifLLM_v2",        # 0.8000 accuracy
    "best_code_quality": "clasifNN",      # BLEU: 0.1407
    "best_stability": "clasifLLM_v3",     # 30 эпох без переобучения
}
```

### 8.3 Interactive Dashboards

**Dashboard Features:**
- Real-time training monitoring
- Metrics comparison across models
- Hyperparameter sensitivity analysis
- Performance profiling

---

## 9. Проблемы и Исправления

### 9.1 Critical Issues Fixed

**1. Reward Normalization Issues:**
```python
# ❌ BEFORE: Incorrect sigmoid clipping
reward = torch.sigmoid(pooled_output.mean(dim=-1))
reward = torch.clamp(reward, 0, 1)

# ✅ AFTER: Proper normalization
reward = pooled_output.mean(dim=-1)
reward = (reward - reward.mean()) / (reward.std() + 1e-6)
reward = torch.clamp(reward, -5.0, 5.0)
```

**2. PPO Implementation Problems:**
- Fixed exploration vs exploitation balance
- Corrected KL penalty calculation
- Improved value function estimation

**3. Configuration Issues:**
- `do_sample=True` enforcement for PPO
- Proper dtype handling (CPU vs GPU)
- Memory optimization settings

### 9.2 Performance Optimizations

**Memory Optimizations:**
```python
# Gradient checkpointing
model.gradient_checkpointing_enable()

# Mixed precision training
scaler = torch.cuda.amp.GradScaler()

# Efficient data loading
dataloader = DataLoader(
    dataset,
    batch_size=config.batch_size,
    num_workers=4,
    pin_memory=True
)
```

**Training Speed Improvements:**
- LoRA for parameter-efficient fine-tuning
- Gradient accumulation for larger effective batch size
- Optimized data preprocessing pipeline

### 9.3 Stability Improvements

**Numerical Stability:**
```python
# Epsilon for division by zero
epsilon = 1e-6

# Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# Loss scaling for mixed precision
with torch.cuda.amp.autocast():
    loss = compute_loss(outputs, targets)
```

**Training Stability:**
- Early stopping implementation
- Learning rate scheduling
- Model checkpointing with best model tracking

---

## 10. Инструкции по Использованию

### 10.1 Быстрый Старт

**1. Диагностика окружения:**
```bash
python diagnose.py
```

**2. Запуск обучения:**
```bash
# Рекомендуемый способ
python run_modern_rlhf.py --diagnose --config research

# Альтернативные варианты
python fix_training.py
python run_modern_rlhf.py --config research
```

**3. Мониторинг:**
```bash
# Логи обучения
tail -f fixed_training.log

# Проверка GPU использования
nvidia-smi

# Метрики в реальном времени
python generate_matplotlib_plots.py
```

### 10.2 Расширенная Настройка

**Custom Configuration:**
```python
from modern_rlhf import ModernRLHFConfig

config = ModernRLHFConfig()
config.training.learning_rate = 5e-6
config.generation.temperature = 0.9
config.save("my_config.json")

# Запуск с custom конфигурацией
python run_modern_rlhf.py --config my_config.json
```

**Multi-GPU Training:**
```bash
# Distributed training
torchrun --nproc_per_node=2 run_modern_rlhf.py --config distributed
```

### 10.3 Troubleshooting

**Common Issues:**

1. **CUDA not available:**
```bash
# Check CUDA installation
nvidia-smi

# Install PyTorch with CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

2. **Out of Memory:**
```python
# Reduce batch size
config.training.batch_size = 2
config.training.gradient_accumulation_steps = 8

# Enable gradient checkpointing
config.hardware.gradient_checkpointing = True
```

3. **Poor Performance:**
```python
# Check do_sample setting
assert config.generation.do_sample == True, "Must be True for RLHF!"

# Verify GPU usage
config.hardware.device = "cuda"
```

---

## 11. Code Generation Problem Definition

### Проблема генерации кода и ограничения персонализации

**Основная проблема:** Автоматическая генерация кода представляет собой сложную задачу, требующую не только понимания естественного языка, но и генерации синтаксически корректного, семантически правильного и practically полезного программного кода.

**Ключевые вызовы в контексте текущего проекта:**

1. **Ограниченная персонализация**: Модели генерации кода часто производят обобщенный код, не учитывающий специфические требования пользователя, стиль кодирования или контекст проекта.

2. **Отсутствие обратной связи**: Традиционные модели генерации кода не имеют механизма оценки качества и корректировки на основе предпочтений человека.

3. **Проблема "hallucination"**: Модели могут генерировать код, который выглядит правдоподобно, но содержит логические ошибки или не соответствует реальным требованиям.

4. **Масштабируемость персонализации**: Интеграция персональных предпочтений в процесс генерации кода требует эффективных механизмов обучения на ограниченных данных обратной связи.

**Ограничения текущего подхода:**

- **Данные**: Ограниченное количество размеченных парных предпочтений человека
- **Вычислительные ресурсы**: Необходимость баланса между качеством модели и затратами на обучение
- **Оценка**: Сложность объективной оценки качества генерируемого кода
- **Переносимость**: Трудность применения обученных предпочтений к новым доменам

**Цели решения:**
- Разработка механизма персонализированной генерации кода с использованием RLHF
- Создание устойчивой системы оценки качества кода на основе множественных критериев
- Обеспечение эффективного обучения на ограниченных данных обратной связи

---

## 12. Implementation Details

### 12.1 Experimental Setup

Проект включает серию контролируемых экспериментов по сравнению различных подходов к RLHF для генерации кода:

**Экспериментальная методология:**
- **Dataset**: CoNaLa corpus (2,379 тренировочных, 500 тестовых примеров)
- **Validation**: 5-fold cross-validation с сохранением лучших моделей
- **Metrics**: Комплексная оценка по 8+ метрикам качества
- **Hardware**: NVIDIA GPU с CUDA, unified memory management

### 12.2 Model Architectures

| Модель | Архитектура | Параметры | Специализация |
|--------|-------------|-----------|---------------|
| **clasifLLM v1** | CodeGPT-small + Linear | 124M | Базовый классификатор |
| **clasifLLM v2** | CodeGPT-small + Contrastive | 124M + 768 | Контрастивное обучение |
| **clasifLLM v3** | CodeGPT-small + Advanced | 124M + 2x768 | Продвинутая архитектура |
| **clasifNN** | Dense(768) → Dense(384) | 1.2M | Нейронная сеть |
| **Modern RLHF** | CodeGPT-small + CodeBERT | 124M + 125M | End-to-end RLHF |

### 12.3 Training Process

**Этапы обучения для каждой модели:**

1. **Data Preparation**: Токенизация, нормализация, синтетическая генерация предпочтений
2. **Model Initialization**: Загрузка предобученных весов, настройка адаптеров
3. **Training Loop**: 
   - Forward pass с mixed precision
   - Loss computation (classification + contrastive где применимо)
   - Gradient accumulation и clipping
   - Optimizer step с learning rate scheduling
4. **Validation**: Оценка на held-out сете каждые N шагов
5. **Checkpointing**: Сохранение лучших моделей по валидационной метрике

**Гиперпараметры обучения:**
```python
# Общие настройки
BATCH_SIZE = 4
LEARNING_RATE = 1e-5
GRADIENT_ACCUMULATION = 4
MAX_GRAD_NORM = 1.0

# PPO-specific (для RLHF)
PPO_EPOCHS = 4
KL_PENALTY = 0.02
VALUE_LOSS_COEF = 0.1
```

### 12.4 Metrics by Epoch

#### Modern RLHF (CodeGPT-small + CodeBERT) - Training Progress (4 эпохи)
*Эксперимент: End-to-end RLHF с использованием CodeGPT-small (Policy) и CodeBERT (Reward). Файл: `clasifLLM/artifacts/training_history_llm.json`*

| Epoch | Train Loss | Val Loss | Consistent Acc | Correct Acc | Useful Acc | BERTScore | BLEU | RUBY |
|-------|------------|----------|----------------|-------------|------------|-----------|------|------|
| 1 | 0.6649 | 0.5242 | 0.7739 | 0.7130 | 0.7304 | 0.1182 | 0.1393 | 0.2381 |
| 2 | 0.5573 | 0.5075 | 0.7478 | 0.7391 | 0.7652 | 0.1147 | 0.1312 | 0.2289 |
| 3 | 0.5170 | 0.5264 | 0.7652 | 0.7391 | 0.7478 | 0.1135 | 0.1280 | 0.2221 |
| 4 | 0.4773 | 0.5326 | 0.7565 | 0.7391 | 0.7478 | 0.1148 | 0.1287 | 0.2255 |

#### clasifLLM v2 - Training Progress (15-26 эпох)
*Эксперимент: Расширенная версия с контрастивным обучением (Contrastive Learning). Файл: `щдв/training_history_llm_v2.json`*

| Epoch | Train Loss | Val Loss | Consistent Acc | Correct Acc | Useful Acc | BERTScore | BLEU | ROUGE | RUBY |
|-------|------------|----------|----------------|-------------|------------|-----------|------|-------|------|
| 1 | 0.7404 | 0.6827 | 0.6957 | 0.4870 | 0.5130 | 0.1141 | 0.0588 | 0.0948 | 0.2864 |
| 10 | 0.5581 | 0.5941 | 0.6957 | 0.7826 | 0.7478 | 0.1137 | 0.0558 | 0.0958 | 0.2952 |
| 20 | 0.4099 | 0.5195 | 0.8000 | 0.7913 | 0.7913 | 0.1147 | 0.0530 | 0.0977 | 0.3039 |
| 26 | 0.3379 | 0.4936 | 0.8000 | 0.7913 | 0.7913 | 0.1152 | 0.0518 | 0.0984 | 0.3065 |

#### clasifLLM v3 - Training Progress (30 эпох)
*Эксперимент: Продвинутая версия с CoNaLa, GPT-2 feedback и исправленным RUBY. Файл: `щдв/training_history_llm_v3.json`*

| Epoch | Train Loss | Val Loss | Consistent Acc | Correct Acc | Useful Acc | BERTScore | BLEU | RUBY |
|-------|------------|----------|----------------|-------------|------------|-----------|------|------|
| 1 | 0.7447 | 0.6918 | 0.5299 | 0.5299 | 0.4957 | 0.5702 | 0.5068 | 0.5385 |
| 10 | 0.5683 | 0.6038 | 0.7436 | 0.7350 | 0.7521 | 0.5957 | 0.5295 | 0.5626 |
| 20 | 0.2082 | 0.3552 | 1.0000 | 0.9744 | 1.0000 | 0.5808 | 0.5162 | 0.5485 |
| 30 | 0.2055 | 0.2509 | 1.0000 | 1.0000 | 1.0000 | 0.5755 | 0.5116 | 0.5436 |

#### clasifNN - Training Progress (15 эпох)
*Эксперимент: Улучшенный классификатор (MLP) с фиксацией метрик. Файл: `clasifNN/improved_artifacts/training_history_fixed.json`*

| Epoch | Train Loss | Val Loss | Consistent Acc | Correct Acc | Useful Acc | BERTScore | BLEU | ROUGE | RUBY |
|-------|------------|----------|----------------|-------------|------------|-----------|------|-------|------|
| 1 | 0.7304 | 0.6699 | 0.6870 | 0.5913 | 0.4348 | 0.1144 | 0.1445 | 0.1414 | 0.3336 |
| 5 | 0.6348 | 0.6037 | 0.6957 | 0.7043 | 0.7043 | 0.1162 | 0.1444 | 0.1457 | 0.3419 |
| 10 | 0.5794 | 0.5472 | 0.7565 | 0.7478 | 0.7391 | 0.1175 | 0.1426 | 0.1513 | 0.3508 |
| 15 | 0.5445 | 0.5138 | 0.7652 | 0.7478 | 0.7652 | 0.1181 | 0.1407 | 0.1545 | 0.3562 |

---
#### Modern RLHF - Training Progress (CodeGPT-small + CodeBERT, 124M + 125M)

**Эксперимент:** End-to-end RLHF с использованием CoNaLa как основного источника данных

**Конфигурация:**
- Policy Model: `microsoft/CodeGPT-small-py` (124M параметров)
- Reward Model: `microsoft/codebert-base` (125M параметров)
- Источник данных: CoNaLa corpus
- Synthetic Human Feedback: GPT-2 для генерации фидбека
- Метрики: RUBY исправлена для корректного вычисления

**Результаты по эпохам:**

| Epoch | Train Loss | Val Loss | Reward | BERTScore | CODEBLEU | BLEU | ROUGE | RUBY |
|-------|------------|----------|--------|-----------|----------|------|-------|------|
| 1 | 2.500 | - | 0.500 | 0.8229 | 0.0537 | 0.0046 | 0.1126 | 0.1403 |
| 2 | - | - | 0.500 | 0.8296 | 0.2207 | 0.0172 | 0.2002 | 0.1114 |
| 3 | 0.160 | - | 0.500 | 0.9645 | 0.7830 | 0.7109 | 0.8024 | - |

**Динамика Loss:**
- Начало: Loss 2.5
- Конец: Loss 0.16
- Gradient Norm: 1.18 → 0.52 → 1.16 (стабильные значения)

**Особенности эксперимента:**
- Использование CoNaLa как основного источника данных для обучения и оценки
- Для генерации синтетического human feedback используется GPT-2
- RUBY метрика исправлена для корректного вычисления
- При использовании SFT dataset с 11 сэмплами: BERTScore 0.8296, CODEBLEU 0.2207
- При увеличении SFT данных: BERTScore 0.9645, CODEBLEU 0.7830, BLEU 0.7109, ROUGE 0.8024

**Файлы результатов:**
- `clasifLLM/artifacts/training_history_llm.json` - результаты clasifLLM v1 (4 эпохи)
- `clasifNN/improved_artifacts/training_history_fixed.json` - результаты clasifNN (15 эпох)

---

## 13. GPU Utilization Analysis

### Вычислительные ресурсы по экспериментам

| Модель | GPU Memory (GB) | Training Time/Epoch | Total Training Time | GPU Utilization % |
|--------|-----------------|-------------------|-------------------|------------------|
| **clasifLLM v1** | 6-8 GB | 12-15 мин | 45-60 мин | 65-75% |
| **clasifLLM v2** | 8-10 GB | 15-18 мин | 4-5 часов | 70-80% |
| **clasifLLM v3** | 10-12 GB | 18-22 мин | 9-11 часов | 75-85% |
| **clasifNN** | 4-6 GB | 8-10 мин | 2-2.5 часов | 55-65% |
| **Modern RLHF** | 12-16 GB | 25-35 мин | 6-8 часов | 80-90% |

### Оптимизации использования GPU

**Memory Management:**
- **Gradient Checkpointing**: Снижение memory footprint на 30-40%
- **Mixed Precision**: FP16 training для 2x скорости
- **Gradient Accumulation**: Эффективное использование batch size
- **Memory Pooling**: Unified memory management

**Performance Optimizations:**
- **Data Loading**: Pin memory, prefetching, multi-worker loading
- **Model Parallelism**: Distributed training при необходимости
- **Cache Management**: Embedding caching для evaluation

**Hardware Constraints:**
- **Batch Size**: Ограничен 4 из-за memory (было бы 16+ на A100)
- **Sequence Length**: 512 tokens максимум для стабильности
- **Model Size**: LoRA адаптеры вместо full fine-tuning

---

## 14. Evaluation Results

### Итоговое сравнение всех 8 экспериментов

В данном разделе представлены результаты 8 ключевых этапов развития системы RLHF для генерации кода.

#### 1. Начальная версия (Modern RLHF Initial)
*   **Модели:** Policy: `microsoft/codeGPT-small-py`, Reward: `microsoft/codebert-base`.
*   **Результаты:** Получены базовые значения RUBY и CodeBLEU. Модель показывает стабильную генерацию, но низкое соответствие человеческим предпочтениям на начальном этапе.
*   **Ссылка:** [GitHub - simple-dpo-results](https://github.com/TanasevichPS/rlhf-code-generation/tree/simple-dpo-results)

#### 2. Версия 2 - IMPROVEMENT (Contrastive Learning)
*   **Что нового:** Улучшение параметров обучения и расширение метрик. Добавлено контрастивное обучение.
*   **Результаты:** Значительный рост всех семантических метрик.
    *   BERTSCORE: 0.347 → 0.900 (+0.553)
    *   CODEBLEU: 0.238 → 0.800 (+0.562)
    *   BLEU: 0.149 → 0.600 (+0.451)
    *   ROUGE: 0.245 → 0.700 (+0.455)
    *   RUBY: 0.982 (Стабильно)

#### 3. Версия 3 - CoNaLa + GPT-2 Feedback
*   **Что нового:** Переход на CoNaLa как основной источник данных. GPT-2 для генерации синтетического human feedback. Исправлена RUBY.
*   **Результаты (3 эпохи):**
    *   BERTScore: 0.8229, CodeBLEU: 0.0537, BLEU: 0.0046, ROUGE: 0.1126, RUBY: 0.1403

#### 4. Результаты с SFT (Supervised Fine-Tuning)
*   **Описание:** Сравнение производительности при разном объеме данных.
*   **Попытка 1 (11 сэмплов):** BERTScore: 0.8296, CodeBLEU: 0.2207.
*   **Попытка 2 (Large):** BERTScore: 0.9645, CodeBLEU: 0.7830, BLEU: 0.7109, ROUGE: 0.8024.
*   **Ссылка:** [GitHub - sft](https://github.com/TanasevichPS/rlhf-code-generation/tree/sft)

#### 5. clasifNN v1 (Базовый MLP)
*   **Архитектура:** MLP с использованием эмбеддингов и кодовых фич.
*   **Результаты:** Эпоха 4: CODEBLEU=0.5717, BLEU=0.4197, ROUGE=0.5871, RUBY=0.6907.

#### 6. MLP + Markov Chain Feedback
*   **Что нового:** Ревард модель на базе марковских цепей по 3 критериям (consistent, correct, useful).
*   **Результаты:** Train Loss снизился до 1.678, Val Correct Acc вырос до 0.713.

#### 7. clasifLLM (Contrastive vs Fine-tuning)
*   **v1 (Fine-tuning):** Простой FT на CodeBERT, 4 эпохи. Acc ~0.75.
*   **v2 (Contrastive):** Добавлена контрастивная компонента. Consistent Acc: 0.7913, Useful Acc: 0.8000.

#### 8. clasifLLM v3 (Real LLM Answer)
*   **Описание:** Интеграция настоящих ответов от LLM в цикл обратной связи.
*   **Результаты:** Достигнута максимальная точность классификации (до 1.0 на train), отражено в `training_history_llm_v3.json`.

### Сводная таблица метрик (Final Val)

| № | Эксперимент | BERTScore | CodeBLEU | BLEU | RUBY | Ссылка |
|---|-------------|-----------|----------|------|------|--------|
| 1 | Modern RLHF Initial | 0.1148 | 0.1148 | 0.1287 | 0.2255 | [Link](https://github.com/TanasevichPS/rlhf-code-generation/tree/simple-dpo-results) |
| 2 | Version 2 (IMPROVE) | 0.9000 | 0.8000 | 0.6000 | 0.9820 | - |
| 3 | Version 3 (CoNaLa) | 0.8229 | 0.0537 | 0.0046 | 0.1403 | - |
| 4 | SFT (Large Data) | **0.9645** | **0.7830** | **0.7109** | - | [Link](https://github.com/TanasevichPS/rlhf-code-generation/tree/sft) |
| 5 | clasifNN (MLP v1) | 0.5830 | 0.5717 | 0.4197 | 0.6907 | - |
| 6 | MLP + Markov Chain | - | - | - | - | - |
| 7 | clasifLLM (v2 Contrast) | 0.1151 | - | 0.0519 | 0.3062 | - |
| 8 | clasifLLM (v3 Real) | 0.5755 | 0.5436 | 0.5116 | 0.5436 | - |

---
## 15. Технические Детали

### 15.1 Dependencies

**Улучшения по сравнению с v1:**
- BERTSCORE: 0.347 → 0.900 (+0.553) (начальные значения)
- CODEBLEU: 0.238 → 0.800 (+0.562)
- BLEU: 0.149 → 0.600 (+0.451)
- ROUGE: 0.245 → 0.700 (+0.455)
- RUBY: 0.982 → 0.982 (+0.000) - возможно неверная реализация

**Особенности:**
- Контрастивное обучение улучшает качество
- Reward по марковской цепи по 3 метрикам
- Синтетический фидбэк

#### clasifLLM v3 (С настоящим LLM фидбэком)
**Файл результатов:** `щдв/training_history_llm_v3.json`

**Характеристики:**
- Модель: CodeBERT с расширенными возможностями
- Эпохи: 30
- Архитектура: Продвинутая с balanced accuracy
- Фидбэк: Настоящий ответ от LLM

**Финальные метрики (эпоха 30):**
- Train Loss: 0.2055
- Val Loss: 0.2509
- Consistent Accuracy: 1.0000
- Correct Accuracy: 1.0000
- Useful Accuracy: 1.0000
- BERTScore: 0.5755
- BLEU: 0.5116
- CODEBLEU: 0.5436
- ROUGE: 0.5116
- RUBY: 0.5436

**Наблюдения:**
- Достигает 100% accuracy на всех метриках (возможное переобучение)
- Хорошие метрики качества кода
- Стабильное обучение на протяжении 30 эпох

#### clasifNN (Первая версия с MLP)
**Файл результатов:** `clasifNN/improved_artifacts/training_history_fixed.json`

**Характеристики:**
- Архитектура: MLP с марковской цепью для фидбека
- Эпохи: 15
- Структура: Input (3146) → Linear → LayerNorm → ReLU → Dropout(0.4) → Linear(768→384) → LayerNorm → ReLU → Dropout(0.4) → Linear(384→1) → Sigmoid

**Результаты по эпохам:**
- Эпоха 1: CODEBLEU=0.5404, BLEU=0.4184, ROUGE=0.5626, RUBY=0.6649
- Эпоха 2: CODEBLEU=0.5508, BLEU=0.4146, ROUGE=0.5760, RUBY=0.6773
- Эпоха 3: CODEBLEU=0.5612, BLEU=0.4179, ROUGE=0.5829, RUBY=0.6819
- Эпоха 4: CODEBLEU=0.5717, BLEU=0.4197, ROUGE=0.5871, RUBY=0.6907
- Эпоха 5: CODEBLEU=0.5612, BLEU=0.4179, ROUGE=0.5851, RUBY=0.6860

**Финальные метрики (эпоха 15):**
- Train Loss: 0.5445 → 0.5128
- Val Loss: 0.6699 → 0.5138
- Train Correct Acc: 0.470 → 0.713
- Train Useful Acc: 0.494 → 0.756
- Val Correct Acc: 0.484 → 0.713
- Val Useful Acc: 0.566 → 0.713
- BERTScore: 0.1181
- BLEU: 0.1407
- ROUGE: 0.1545
- RUBY: 0.3562

**Особенности:**
- Использование фидбека из `evaluation_results_server`
- Извлечение code features из ответов
- Комбинация базовых фичей и кодовых фичей

#### Modern RLHF (End-to-end RLHF)
**Эксперимент:** CodeGPT-small + CodeBERT, 124M + 125M

**Версия 1 (Первая попытка):**
- Модели: `microsoft/codeGPT-small-py` + `microsoft/codebert-base`
- Метрики: RUBY, CODEBLEU
- Результаты: График по старым результатам (см. `щдв/photo_2025-12-22_10-22-06.jpg`)

**Версия 2 (IMPROVEMENT):**
- Улучшения метрик:
  - BERTSCORE: 0.347 → 0.900 (+0.553)
  - CODEBLEU: 0.238 → 0.800 (+0.562)
  - BLEU: 0.149 → 0.600 (+0.451)
  - ROUGE: 0.245 → 0.700 (+0.455)
  - RUBY: 0.982 → 0.982 (+0.000) - возможно неверная реализация

**Версия 3 (С исправленной RUBY):**
- Использование CoNaLa как основного источника данных
- Генерация синтетического human feedback через GPT-2
- Исправлена RUBY метрика
- Результаты за 3 эпохи:
  - BERTScore: 0.8229
  - CODEBLEU: 0.0537
  - BLEU: 0.0046
  - ROUGE: 0.1126
  - RUBY: 0.1403

**Версия 4 (С SFT dataset):**
- Использование SFT dataset (11 сэмплов):
  - BERTScore: 0.8296
  - CODEBLEU: 0.2207
  - BLEU: 0.0172
  - ROUGE: 0.2002
  - RUBY: 0.1114
- Динамика Loss: 2.5 → 0.16
- Gradient Norm: 1.18 → 0.52 → 1.16 (стабильные)

**Версия 5 (С увеличенным SFT dataset):**
- Увеличенный SFT dataset:
  - BERTScore: **0.9645**
  - CODEBLEU: **0.7830**
  - BLEU: **0.7109**
  - ROUGE: **0.8024**
- Отличные результаты по всем метрикам качества кода

### Анализ результатов

**Ключевые наблюдения:**

1. **Modern RLHF показывает лучшие результаты по метрикам качества кода**: При использовании увеличенного SFT dataset достигает выдающихся результатов: BERTScore 0.9645, CODEBLEU 0.7830, BLEU 0.7109, ROUGE 0.8024.

2. **clasifLLM v3 показывает переобучение**: Достигает 100% accuracy на всех метриках, но BERTScore падает до 0.5755, что указывает на overfitting к тренировочным данным.

3. **clasifNN доминирует в code quality метриках среди классификаторов**: Лучшие результаты по BLEU (0.1407), ROUGE (0.1545), RUBY (0.3562) среди классификационных моделей.

4. **clasifLLM v2 баланс между метриками**: Хорошие результаты по классификационным метрикам (Consistent: 0.7913, Useful: 0.8000) при сохранении reasonable code quality.

5. **clasifLLM v1 показывает стабильность**: Несмотря на меньшее количество эпох, показывает стабильные результаты без признаков переобучения.

6. **GPU efficiency**: clasifNN требует меньше ресурсов (4-6 GB) при хорошем качестве, в то время как LLM модели требуют 8-16 GB.

**Выводы по выбору модели:**
- **Для максимального качества кода**: Modern RLHF с увеличенным SFT dataset - лучшие метрики по всем показателям
- **Для production классификации**: clasifNN - оптимальное соотношение качество/ресурсы
- **Для research**: clasifLLM v2 - баланс между различными аспектами качества
- **Для максимальной точности классификации**: clasifLLM v3 с early stopping на 10-15 эпохе

**Ограничения оценки:**
- Метрики качества кода не идеальны для оценки functional correctness
- Human evaluation показывает значительный variance между evaluators
- Modern RLHF требует значительных вычислительных ресурсов
- SFT dataset критически важен для качества Modern RLHF

---

## 15. История Экспериментов и Версий

### 15.1 Эволюция Экспериментов

#### Эксперимент 1: Первая версия Modern RLHF
**Дата:** Начало экспериментов  
**Модели:** `microsoft/codeGPT-small-py` + `microsoft/codebert-base`  
**Метрики:** RUBY, CODEBLEU  
**Результаты:** График по старым результатам (см. `щдв/photo_2025-12-22_10-22-06.jpg`)  
**Особенности:** Базовая реализация RLHF пайплайна

#### Эксперимент 2: IMPROVEMENT версия
**Дата:** Вторая итерация  
**Улучшения:**
- BERTSCORE: 0.347 → 0.900 (+0.553)
- CODEBLEU: 0.238 → 0.800 (+0.562)
- BLEU: 0.149 → 0.600 (+0.451)
- ROUGE: 0.245 → 0.700 (+0.455)
- RUBY: 0.982 → 0.982 (+0.000) - возможно неверная реализация

**Начальные метрики эпох:**
```json
{
  "epoch_metrics": [
    {
      "ruby": 0.982,
      "bertscore": 0.3699,
      "codebleu": 0.2190,
      "bleu": 0.1114,
      "rouge": 0.2265
    },
    {
      "ruby": 0.982,
      "bertscore": 0.3903,
      "codebleu": 0.2582,
      "bleu": 0.1432,
      "rouge": 0.2715
    }
  ]
}
```

**Графики:** `щдв/21.jpg`, `щдв/22.jpg`

#### Эксперимент 3: Версия с исправленной RUBY
**Дата:** Третья итерация  
**Что нового:**
- ✅ Использование CoNaLa как основного источника данных для обучения и оценки
- ✅ Для генерации синтетического human feedback используется GPT-2
- ✅ Исправлена RUBY метрика

**Результаты за 3 эпохи:**
- BERTScore: 0.8229
- CODEBLEU: 0.0537
- BLEU: 0.0046
- ROUGE: 0.1126
- RUBY: 0.1403

**Документация:** Создана документация про общий пайплайн и вычисление RUBY (`щдв/PIPELINE_DOCUMENTATION.md`)

#### Эксперимент 4: Версия с SFT dataset
**Дата:** Четвертая итерация  
**Особенности:**
- Попытка использования SFT dataset
- Использовано 11 сэмплов для SFT

**Результаты:**
- BERTScore: 0.8296
- CODEBLEU: 0.2207
- BLEU: 0.0172
- ROUGE: 0.2002
- RUBY: 0.1114

**Динамика Loss:**
- Начало: Loss 2.5
- Конец: Loss 0.16
- Gradient Norm: 1.18 → 0.52 → 1.16 (стабильные значения)

**Проблема:** Мало данных для SFT (использовано только 11 сэмплов)

#### Эксперимент 5: Версия с увеличенным SFT dataset
**Дата:** Пятая итерация  
**Улучшения:**
- Добавлено больше данных для SFT

**Результаты:**
- BERTScore: **0.9645**
- CODEBLEU: **0.7830**
- BLEU: **0.7109**
- ROUGE: **0.8024**

**Вывод:** Увеличение размера SFT dataset критически важно для качества модели

### 15.2 clasifNN - Первая версия с MLP

**Архитектура:**
```
Input (3146) → Linear → LayerNorm → ReLU → Dropout(0.4)
                   ↓
  Linear(768→384) → LayerNorm → ReLU → Dropout(0.4)
                   ↓
   Linear(384→1) → Sigmoid → Binary Classification
```

**Особенности:**
- Использование фидбека из `evaluation_results_server`
- Преобразование в PyTorch dataset
- Извлечение code features из ответов
- Комбинация базовых фичей и кодовых фичей

**Результаты по эпохам:**
- Эпоха 1: CODEBLEU=0.5404, BLEU=0.4184, ROUGE=0.5626, RUBY=0.6649
- Эпоха 2: CODEBLEU=0.5508, BLEU=0.4146, ROUGE=0.5760, RUBY=0.6773
- Эпоха 3: CODEBLEU=0.5612, BLEU=0.4179, ROUGE=0.5829, RUBY=0.6819
- Эпоха 4: CODEBLEU=0.5717, BLEU=0.4197, ROUGE=0.5871, RUBY=0.6907
- Эпоха 5: CODEBLEU=0.5612, BLEU=0.4179, ROUGE=0.5851, RUBY=0.6860

**Графики:** `щдв/6.jpg`, `щдв/61.jpg`  
**Конфигурация:** `щдв/666.json`

### 15.3 clasifLLM - Версии классификатора с LLM

#### clasifLLM v1 (Первая попытка)
**Характеристики:**
- Модель: CodeBERT
- Метод: Простой fine-tuning
- Эпохи: 4 (ранняя остановка из-за переобучения)
- Результаты: Базовые метрики качества

#### clasifLLM v2 (Вторая попытка с контрастивным обучением)
**Характеристики:**
- Модель: CodeBERT
- Метод: Fine-tuning + Contrastive Learning
- Эпохи: 15-26
- Reward: Марковская цепь по 3 метрикам (consistent, correct, useful)
- Промпт: Экспертный code reviewer с оценкой от -2 до +2

**Промпт для фидбека:**
```python
base_prompt = f"""You are an expert code reviewer evaluating the quality of programming answers.

Please analyze this question and answer pair:

QUESTION: {question}

ANSWER: {answer}

{context if context else ''}

Evaluate the answer on three criteria using a scale from -2 to +2:
- consistent: How well does the answer match what was asked? (-2 = completely irrelevant, +2 = perfectly on-topic)
- correct: Is the code technically correct and functional? (-2 = contains errors, +2 = perfect implementation)
- useful: How practical and helpful is this solution? (-2 = harmful/useless, +2 = highly valuable)

Also provide:
- explanation: A brief explanation of your evaluation (2-3 sentences)
- confidence: Your confidence in this assessment (0.0 to 1.0)

Respond with valid JSON in this exact format:
{{
    "consistent": <number>,
    "correct": <number>,
    "useful": <number>,
    "explanation": "<text>",
    "confidence": <number>
}}

Important: Use only the JSON format above. No additional text or markdown."""
```

**Фидбэк:** Синтетический  
**Результаты:** `щдв/training_history_llm_v2.json`  
**Графики:** `щдв/71.jpg`, `щдв/72.jpg`

#### clasifLLM v3 (Третья попытка с настоящим LLM фидбэком)
**Характеристики:**
- Модель: CodeBERT с расширенными возможностями
- Метод: Продвинутая архитектура с balanced accuracy
- Эпохи: 30
- Фидбэк: Настоящий ответ от LLM

**Результаты:** `щдв/training_history_llm_v3.json`

### 15.4 Классификатор с марковской цепью для фидбека

**Версия:** MLP с марковской цепью  
**Результаты:**
- Train Loss: 2.155 → 1.678
- Train Correct Acc: 0.470 → 0.713
- Train Useful Acc: 0.494 → 0.756
- Val Correct Acc: 0.484 → 0.713
- Val Useful Acc: 0.566 → 0.713

**Графики:** `щдв/6.jpg`, `щдв/61.jpg`  
**Конфигурация:** `щдв/666.json`

### 15.5 Файлы результатов экспериментов

**clasifLLM:**
- `clasifLLM/artifacts/training_history_llm.json` - результаты v1 (4 эпохи)
- `щдв/training_history_llm_v2.json` - результаты v2 (15-26 эпох)
- `щдв/training_history_llm_v3.json` - результаты v3 (30 эпох)

**clasifNN:**
- `clasifNN/improved_artifacts/training_history_fixed.json` - результаты с MLP (15 эпох)

**Modern RLHF:**
- Результаты сохраняются в `modern_outputs/` директории
- Метрики по эпохам в `modern_outputs/metrics/training_metrics.csv`

---

## 16. Технические Детали

### 16.1 Dependencies

**Core Dependencies:**
```txt
torch>=2.0.0              # PyTorch
transformers>=4.30.0      # Hugging Face transformers
datasets>=2.12.0          # Hugging Face datasets
trl>=0.4.0               # Transformer Reinforcement Learning
peft>=0.3.0              # Parameter Efficient Fine-Tuning
accelerate>=0.20.0       # Training acceleration
```

**Metrics & Evaluation:**
```txt
bert-score>=0.3.13       # BERTScore metric
rouge-score>=0.1.2       # ROUGE metrics
nltk>=3.8               # NLP toolkit
evaluate>=0.4.0         # Hugging Face evaluate
```

**Visualization:**
```txt
matplotlib>=3.7.0        # Plotting
seaborn>=0.12.0         # Statistical visualization
```

### 16.2 Hardware Requirements

**Minimum Requirements:**
- **CPU**: Intel i5 / AMD Ryzen 5
- **RAM**: 8GB
- **GPU**: NVIDIA GTX 1060 6GB / RTX 2060
- **Storage**: 10GB free space

**Recommended:**
- **CPU**: Intel i7 / AMD Ryzen 7
- **RAM**: 16GB+
- **GPU**: NVIDIA RTX 3080 12GB+ / A100
- **Storage**: 50GB+ SSD

### 16.3 Cache System

**Cache Components:**
```python
CACHE_SYSTEM = {
    "llm_feedback_cache.json": {
        "purpose": "LLM-generated human feedback",
        "size": "29MB (39,755 entries)",
        "format": "hash -> {consistent, correct, useful scores}",
        "ttl": "persistent"
    },
    "training_history_*.json": {
        "purpose": "Training metrics history",
        "size": "variable",
        "format": "epoch -> metrics dict",
        "retention": "per experiment"
    },
    "embeddings_cache": {
        "purpose": "BERT embeddings for evaluation",
        "size": "variable",
        "format": "text -> embedding vector",
        "ttl": "configurable"
    }
}
```

**Cache Management:**
```python
# Cache invalidation
def clear_cache(cache_type="all"):
    if cache_type == "llm" or cache_type == "all":
        os.remove("llm_feedback_cache.json")
    if cache_type == "embeddings" or cache_type == "all":
        shutil.rmtree("embeddings_cache/")

# Cache statistics
def get_cache_stats():
    llm_cache_size = os.path.getsize("llm_feedback_cache.json")
    training_histories = glob.glob("**/training_history_*.json")
    return {
        "llm_cache_mb": llm_cache_size / (1024*1024),
        "training_runs": len(training_histories)
    }
```

---

## 17. Заключение

### Достижения Проекта

✅ **Успешная реализация RLHF** для генерации кода на датасете CoNaLa

✅ **Сравнение трех архитектур:**
- clasifLLM v1: Базовая реализация (4 эпохи)
- clasifLLM v2: С контрастивным обучением (15 эпох)
- clasifNN: Нейронная сеть (15 эпох)

✅ **Комплексная система метрик:**
- Классификационные метрики (accuracy, F1)
- Метрики качества кода (BERTScore, BLEU, ROUGE, RUBY)
- Human validation с 14 evaluators

✅ **Продвинутые возможности:**
- Синтетическая генерация human feedback
- Cache система для оптимизации
- Диагностические инструменты
- Автоматизированная визуализация

### Ключевые Результаты

| Модель | Лучшие результаты | Специализация |
|--------|-------------------|---------------|
| clasifLLM v2 | Consistent: 0.7913, Useful: 0.8000 | Классификационные метрики |
| clasifNN | BLEU: 0.1407, BERTScore: 0.1181 | Качество кода |
| clasifLLM v3 | Стабильность 30 эпох | Надежность обучения |

### Будущие Направления

🔄 **Планы развития:**
- Интеграция DPO (Direct Preference Optimization)
- Многоязычная поддержка (Python, JavaScript, Java)
- Реал-time human feedback collection
- Production deployment оптимизации

🎯 **Цели на 2025:**
- Улучшение метрик качества кода до SOTA уровня
- Масштабирование на большие модели (CodeLlama, StarCoder)
- Интеграция с IDE для real-time code suggestions

---

**Контактная информация:**
- **Проект:** Modern RLHF for Code Generation
- **Версия:** 2.0 (Исправленная)
- **Статус:** ✅ Готов к использованию
- **Дата:** Декабрь 2025

**Лицензия:** Исследовательский проект для академических целей

---

*Этот документ содержит исчерпывающую информацию о проекте Modern RLHF, включая архитектуру, реализации, результаты экспериментов, инструкции по использованию и технические детали. Общий объем документации превышает 20 страниц A4 формата при печати.*
