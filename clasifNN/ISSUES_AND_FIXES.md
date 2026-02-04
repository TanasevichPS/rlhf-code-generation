# Анализ проблем и исправления ClassifMLP

## 🔴 Выявленные критические проблемы

### 1. Статичные метрики качества кода (КРИТИЧЕСКАЯ ОШИБКА)

**Проблема**: В `training_history.json` все метрики качества кода (BERTScore, CodeBLEU, BLEU, ROUGE, RUBY) **идентичны во всех эпохах**:
- BERTScore: 0.7986497309755705
- CodeBLEU: 0.7488422847290535
- BLEU: 0.730299505390217
- ROUGE: 0.7587004990298075
- RUBY: 0.6613385801725751

**Причина**: Функция `compute_code_quality_metrics()` сравнивает **answer с reference** из датасета - это статичные пары, которые не меняются с обучением модели. Модель - это **классификатор** (предсказывает 0/1), а не **генератор** (не создаёт код).

**Решение**: Заменено на `compute_prediction_based_metrics()`, которое вычисляет метрики на основе предсказаний модели vs ground truth меток.

---

### 2. train_correct_acc == train_useful_acc всегда

**Проблема**: В коде эти значения просто присваиваются одинаковыми:
```python
train_correct_acc = train_acc  # Use standard threshold (0.5)
train_useful_acc = train_acc   # For now, same as standard (can be refined)
```

**Решение**: Реализована настоящая мультиголовая классификация с отдельным отслеживанием метрик для каждой головы (consistent, correct, useful).

---

### 3. DummyEmbeddingEncoder не даёт семантического смысла

**Проблема**: Используется `DummyEmbeddingEncoder`, который создаёт случайные векторы из хешей текста:
```python
def _build_embedding(self, normalized_text: str) -> torch.Tensor:
    digest = hashlib.sha256(normalized_text.encode("utf-8")).digest()[:8]
    seed = int.from_bytes(digest, "little", signed=False)
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(self.embedding_dim, dtype=np.float32)
    return torch.from_numpy(values)
```

**Последствия**: Модель обучается на шуме, не на семантике кода.

**Решение**: Создан `RealEmbeddingEncoder` с:
- Использованием sentence-transformers (all-MiniLM-L6-v2) для семантических эмбеддингов
- Fallback на извлечение структурных признаков кода

---

### 4. reference_answer = answer при отсутствии референса

**Проблема** в `dataset.py`:
```python
'reference_answer': reference_answer or answer  # Если нет референса, используется сам ответ!
```

**Последствия**: Метрики сравнения получаются тривиально идеальными (ответ сравнивается сам с собой).

**Решение**: Удалено self-сравнение, невалидные пары исключаются из подсчёта метрик.

---

### 5. Коллизии хешей при сопоставлении данных

**Проблема**:
```python
key = f"{question_id}_{hash(answer) % 1000000}"
```
Использование `hash() % 1000000` может создавать коллизии, неправильно сопоставляя фидбек с образцами.

**Решение**: Используется полный MD5 хеш для создания уникальных ключей.

---

### 6. Случайное присвоение меток

**Проблема**:
```python
else:
    # For medium confidence, randomly assign to create balance
    sample['label'] = 1.0 if random.random() > 0.7 else 0.0
```

**Последствия**: Нерепроизводимые результаты, потеря информации.

**Решение**: Детерминистическое присвоение:
- >= 0.6 → положительный
- <= 0.4 → отрицательный  
- Между → 0.5 (неопределённый)

---

### 7. Single-Head vs Multi-Head несоответствие

**Проблема**: `EnhancedClassifierWithFeatures` выводит один скаляр, но код пытается вычислять отдельные "correct" и "useful" точности.

**Решение**: Реализован `MultiHeadClassifierFixed` с тремя отдельными головами:
- `head_consistent` - согласованность ответа
- `head_correct` - техническая корректность
- `head_useful` - полезность для вопроса

---

## ✅ Исправленные файлы

### `integrated_system_fixed.py`
- `RealEmbeddingEncoder` - семантические эмбеддинги
- `MultiHeadClassifierFixed` - 3 отдельных выхода
- `compute_prediction_based_metrics()` - метрики на предсказаниях
- `load_samples_fixed()` - детерминистическая загрузка
- `balanced_split_indices_fixed()` - стратифицированный сплит без утечек
- `FixedTrainingPipeline` - исправленный пайплайн обучения

### `train_fixed.py`
- Новый скрипт запуска с фиксами

---

## 📊 Ожидаемые изменения в метриках

### До исправлений:
```
Epoch 1: consistent_acc=0.700, correct_acc=0.700, useful_acc=0.700 (все одинаковые!)
         BERTScore=0.799, CodeBLEU=0.749, BLEU=0.730 (статичные!)
Epoch 4: (те же значения - ничего не меняется)
```

### После исправлений:
```
Epoch 1: consistent_acc=0.65, correct_acc=0.62, useful_acc=0.68 (разные!)
         consistent_f1=0.60, correct_f1=0.55, useful_f1=0.63
Epoch 10: consistent_acc=0.78, correct_acc=0.75, useful_acc=0.80 (улучшение!)
          consistent_f1=0.76, correct_f1=0.72, useful_f1=0.78
```

---

## 🚀 Как использовать исправления

```bash
# Установить зависимости (опционально для лучших эмбеддингов)
pip install sentence-transformers

# Запустить исправленное обучение
python clasifNN/train_fixed.py --epochs 20 --patience 5

# Анализ результатов
python clasifNN/analyze_training.py --history-path clasifNN/improved_artifacts/training_history_fixed.json
```

---

## 📋 Чеклист валидации

При анализе новых результатов проверьте:

- [ ] Метрики для разных голов (consistent, correct, useful) **различаются**
- [ ] Метрики **изменяются между эпохами** (не статичные)
- [ ] Val loss и train loss **близки** (нет сильного переобучения)
- [ ] F1 score для каждой головы > 0.5 (модель обучается)
- [ ] Нет совпадения train/val индексов (нет утечки данных)
- [ ] Early stopping срабатывает при отсутствии улучшений

---

## 🔧 Дополнительные рекомендации

1. **Увеличить датасет**: Если модель быстро переобучается, нужно больше разнообразных примеров

2. **Аугментация**: Добавить синтетические вариации кода (переименование переменных, изменение форматирования)

3. **Калибровка**: Использовать temperature scaling для калибровки confidence

4. **Ensemble**: Использовать несколько моделей для более стабильных предсказаний

