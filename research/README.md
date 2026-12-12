# Воспроизведение экспериментов

Скрипты подготовки данных, сравнения BM25/Hybrid, реранкеров и генераторов
используют прикладной пакет `news_rag`. Текущая серия — **dates-v2**;
результаты и ограничения — в [отчёте dates-v2](../reports/validation-dates-v2.md).
Предыдущий [отчёт observed-version](../reports/validation.md) сохранён отдельно.
Это разные версии банка и временной политики; их результаты не объединяются.

## Эксперимент A

В `rag-dev` исходная модель для обучения — `BAAI/bge-reranker-v2-m3`
(`953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`). В контроле `NEWS_RAG_RERANKER=off`
сохраняем тот же поиск. Отдельно сравниваем исходные веса BGE с двумя копиями,
обученными на предпочтениях одного судьи. В `Jsame` судья видит контекст генератора,
в `Jind` дополнительно получает независимые доказательства на `as_of`.
В Python для настроек CLI и API используйте `RAG.from_env()`. При прямом
вызове `RAG(index, ...)` задавайте `mode`, `embedder` и `reranker` явно.

1. После временного отбора берём до 50 результатов BM25 и до 50 BGE-M3.
   Объединяем через RRF (`k=60`). Сохраняем `snapshot_id`, `as_of` и до 20 ID в порядке Hybrid.
2. Передаём один пул через `RAG.run(..., candidate_ids=..., snapshot_id=...)`.
   В каждом варианте применяем одинаковую поправку на свежесть от `as_of`
   с полураспадом 7 дней. Сравниваем порядок до и после поправки и фактический
   контекст, до 8 фрагментов и 17 000 символов, максимум два из одной публикации.
3. Фиксируем промпт и `qwen/qwen3.8-27b` через OpenRouter (`deepinfra/fp8`).
   Сравниваем долю полностью правильных, подтверждённых и допустимых на `as_of`
   ответов по независимым эталонам. Recall@20 характеризует общий пул.
   Вклад реранкера измеряем по покрытию фактов в контексте и качеству ответов.

Далее приведены команды воспроизведения архивной валидации от 6 декабря
с отключённым затуханием. Её протоколы и результаты привязаны к исходному прогону.

## Данные и окружение

Текущий банк: 50 dev / 50 закрытых test / 23 reserve. В dev — **43 answer,
5 insufficient_evidence, 2 needs_clarification; 77 фактов**, 37 положительных групп.
В dates-v2 исправлены четыре неоднозначности по источникам и восстановлены три
исторических ответа. Строки test/reserve сохранены побайтно; test не запускается.

| Неизменяемый вход | Идентификатор / SHA256 |
| --- | --- |
| Bank `hw3-dates-v2/manifest.json` | `0f4bbdd60209476c85513912ad5de139c0a772d29398a3640e40db17a5453521` |
| SQLite snapshot | `4a5134b0c9c24015aa3d3ff3912691ac` |
| SQLite SHA256 | `a9fa6559c3eb5cc81660388cfcc1def96d4e2e91643534bb2a4860017ad1cb46` |
| BGE-M3 `vectors.npy` | `249493ee81c79cc38e7d3d503771a6ae14d0f1fbb589cfa0824d0a0592f1f8a3` |

Индекс содержит 150 707 поисковых публикаций и 196 635 фрагментов; матрица —
196 635 × 1024 float32. Политика `first-version-by-publication-v2` предполагает,
что первый сохранённый текст доступен с публикации; последующие версии — со
своего наблюдения. Для веб-архива календарный день консервативно заканчивается
по Москве. Исторические правки до выгрузки неизвестны. В whole-corpus MVP
будущие документы отфильтрованы из кандидатов, но могут влиять на BM25 IDF.

Исходные тексты, банк с закрытыми метками, веса и полные журналы не входят в Git.
Для повторения нужны эти private inputs, каталог `<index>.bge-m3/` с согласованным
`metadata.json` и зарегистрированный Hybrid pool. Одного клонирования недостаточно.
Команды выполняются из **`news-rag/research`**, Python 3.12:

```bash
RAG_ROOT="$(cd .. && pwd)"
python3.12 -m venv "$RAG_ROOT/.venv"
RAG_PY="$RAG_ROOT/.venv/bin/python"
"$RAG_PY" -m pip install -e "${RAG_ROOT}[semantic]" \
  -r "$RAG_ROOT/requirements-data.txt" -r "$RAG_ROOT/requirements-dev.txt"
BANK="/absolute/path/to/hw3-dates-v2"
INDEX="/absolute/path/to/hw3-dates-v2/news.sqlite3"
POOL="/absolute/path/to/registered-dates-v2-hybrid.json"
RUN="$(pwd)/artifacts/new-dates-v2-run"
RETRIEVAL_PROTOCOL="$(pwd)/experiments/dates_v2/retrieval_protocol.json"
RERANKERS_PROTOCOL="$(pwd)/experiments/dates_v2/rerankers_protocol.json"
PRICING="$(pwd)/experiments/dates_v2/pricing.json"
mkdir -p "$RUN"
```

Для текущих локальных модельных прогонов заранее загрузите закреплённые веса
BGE-M3 и BGE-reranker-v2-m3; ревизии заданы в пакете и протоколах.
Новые результаты пишутся в новые каталоги. Протоколы и frozen inputs не меняются
ради обхода SHA-проверок; пересборка индекса требует нового банка и протокола.

## Подготовка и локальный поиск

`prepare_corpus.py` проверяет версии, точные тексты, координаты и token guards;
нужны входные манифесты `docs/reference/` и кешированные E5 tokenizers.
`revalidate_dev_dates.py` создаёт новую версию dev из исходного source-reviewed
банка, проверяет временные условия и побайтную сохранность test/reserve.
`build_vectors_mps.py` нужен только при отсутствии матрицы: это затратный прогон,
новая векторизация не заменяет зафиксированную матрицу для точного повторения.

```bash
"$RAG_PY" experiments/analysis/prepare_corpus.py --help
"$RAG_PY" experiments/analysis/revalidate_dev_dates.py --help
"$RAG_PY" experiments/analysis/build_vectors_mps.py --help
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$RAG_PY" experiments/analysis/compare_retrieval_dev.py \
  --mode bm25 --device cpu --data "$BANK" --index "$INDEX" \
  --protocol "$RETRIEVAL_PROTOCOL" --out "$RUN/bm25.json"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$RAG_PY" experiments/analysis/compare_retrieval_dev.py \
  --mode hybrid --device mps --data "$BANK" --index "$INDEX" \
  --protocol "$RETRIEVAL_PROTOCOL" --baseline "$RUN/bm25.json" --out "$RUN/hybrid.json"
for arm in none bge-m3; do
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$RAG_PY" experiments/analysis/compare_rerankers_dev.py \
    --reranker "$arm" --device mps --data "$BANK" --index "$INDEX" --pool "$POOL" \
    --protocol "$RERANKERS_PROTOCOL" --out "$RUN/reranker-$arm.json"
done
```

Реранкеры используют зарегистрированный `$POOL`, а не произвольную новую выдачу:
тайминги меняют SHA результата. Для нового pool регистрируется новый протокол.
Измеряйте задержки без конкурирующих модельных процессов. Эти команды не вызывают
платные API; seed-покрытие контекста не заменяет оценку готовых ответов.

## Сравнение BGE-M3, E5-small и E5-base

Все три Hybrid-конфигурации используют один dates-v2 индекс, один dev-набор и
одинаковый отбор контекста. Нужны закреплённые локальные веса трёх энкодеров,
в том числе `multilingual-e5-small` и `multilingual-e5-base`, и три матрицы при
`$INDEX`. Если E5-матрицы есть только у прежнего снимка, подготовьте их через
`prepare_corpus.py --reuse-index` с `--reuse-embedder e5-small` и
`--reuse-embedder e5-base`. Повторное использование разрешено после полной
проверки соответствия упорядоченных фрагментов и нормализации векторов.
Хеши всех матриц закреплены в `embedding_protocol.json`.

```bash
ENCODER_PROTOCOL="$(pwd)/experiments/dates_v2/embedding_protocol.json"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$RAG_PY" experiments/analysis/compare_retrieval_dev.py \
  --mode hybrid --embedder bge-m3 --device mps --data "$BANK" --index "$INDEX" \
  --protocol "$ENCODER_PROTOCOL" --out "$RUN/embedding-bge-m3.json"
for arm in e5-small e5-base; do
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$RAG_PY" experiments/analysis/compare_retrieval_dev.py \
    --mode hybrid --embedder "$arm" --device mps --data "$BANK" --index "$INDEX" \
    --protocol "$ENCODER_PROTOCOL" --baseline "$RUN/embedding-bge-m3.json" \
    --out "$RUN/embedding-$arm.json"
done
```

Запуски идут последовательно. Время загрузки модели, latency всех запросов и
latency после первого запроса сохраняются отдельно. `--baseline` для E5
строит парные интервалы разницы с BGE-M3 по группам событий.

## Три генератора и контроль без реранкера

Все три генератора запускаются **заново** на одинаковых фиксированных контекстах:
`qwen36` = Qwen3.6-35B-A3B, `qwen38` = Qwen3.8-27B, `gemma4` = Gemma-4-31B-IT.
Model ID, provider `deepinfra/fp8`, цены, промпт и контексты закреплены в плане;
fallback и автоматические повторы запрещены. Старые ответы Qwen не используются.
Это сравнение генерации на готовых контекстах, не замер полного RAG SLA.

Подготовка плана не вызывает модели/API. До 150 запросов на MVP получают общий
потолок $3,90; после выбора генератора ещё до 50 запросов без реранкера — $0,90.
Вместе с прежними $0,04280125 это меньше согласованных $5. Лимиты двух каталогов
учитываются отдельно; бюджеты новых планов проверяются в сумме до исполнения.

```bash
"$RAG_PY" experiments/analysis/compare_generators_dev.py \
  --data "$BANK" --index "$INDEX" --contexts "$RUN/reranker-bge-m3.json" \
  --pricing "$PRICING" --output "$RUN/generators" --budget-usd 3.90 \
  --models qwen36 qwen38 gemma4
```

Следующая команда платная: выполняйте только просмотренный план с согласованным
бюджетом. Подставьте **точный SHA плана** из подготовки. Ключ читается из локального
`.env` только при `--execute`; ключ, `.env`, ответы и review packets не коммитятся.

```bash
"$RAG_PY" experiments/analysis/compare_generators_dev.py --output "$RUN/generators" \
  --execute --approved-plan-sha256 "<reviewed-plan-sha256>" --dotenv "$RAG_ROOT/.env"
```

После оценки выберите один alias и создайте отдельный план baseline на тех же
вопросах, с контекстом `none`; он исполняется той же командой с **его** SHA:

```bash
CHOSEN="qwen38" # выбран в сохранённом опыте; для нового запуска используйте его результат
"$RAG_PY" experiments/analysis/compare_generators_dev.py \
  --data "$BANK" --index "$INDEX" --contexts "$RUN/reranker-none.json" \
  --pricing "$PRICING" --output "$RUN/baseline" --budget-usd 0.90 --models "$CHOSEN"
```

Резерв стоимости сохраняется до HTTP-запроса. Неизвестный исход не повторяется,
ошибки формата/API сохраняются в знаменателе 50 вопросов каждого варианта.

## Оценка и быстрые проверки

```bash
for arm in qwen36 qwen38 gemma4; do
  "$RAG_PY" experiments/analysis/evaluate_rag_dev.py score \
    --data "$BANK" --index "$INDEX" --plan "$RUN/generators/plan.json" \
    --records-dir "$RUN/generators/records" --arm "$arm" --out "$RUN/scorecard-$arm.json"
done
"$RAG_PY" experiments/analysis/evaluate_rag_dev.py blind --help
"$RAG_PY" experiments/analysis/evaluate_rag_dev.py unblind --help
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$RAG_PY" -m unittest discover \
  -s experiments/analysis -p 'test_*.py' -v
```

`score` проверяет формат и источники без API; семантика остаётся `pending` до
source-grounded reviews (`score --reviews`). `blind` скрывает названия вариантов,
`unblind` проверяет хеши и возвращает оценки к ответам. Нужна новая разметка каждой
новой генерации; LLM-разметка не является человеческой проверкой истинности новостей.
Baseline оценивается тем же `score` с его каталогом плана/ответов и выбранным alias.
Тесты используют синтетические данные и mocks, не требуют private inputs, моделей
или платных вызовов. У каждого CLI есть `--help`; у оценки — отдельная справка
для `score`, `blind`, `unblind`.
