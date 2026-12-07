"""Russian-language report of the completed, sealed four-benchmark experiment."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from research.language_resources.storage import digest_file, read_json, safe_target
from .task_cycle import _hash, published_manifest, protocol


LABELS = {
    "lemma_rank": "Совпадение лемм",
    "frequency_rank": "Частоты лемм",
    "sense_rank": "Путь через синсет",
    "lexical_difficulty": "Лексические контрасты",
    "sense_difficulty": "Контрасты по синсетам",
    "geometry_difficulty": "Соседство кандидатов",
    "sensitivity_difficulty": "Чувствительность порядка",
    "accepted": "Принято",
    "rejected": "Отклонено",
    "inconclusive": "Неопределённо",
}


def _v(x, n=4):
    return "—" if x is None else f"{x:.{n}f}".replace(".", ",")


def _effect(e):
    return f"{_v(e['mean'])} [{_v(e['lo'])}, {_v(e['hi'])}]"


def report(work):
    work = Path(work)
    directory, manifest = published_manifest(work)
    source = safe_target(work, manifest["evaluation"])
    if digest_file(source) != manifest["evaluation_sha256"]:
        raise ValueError("Evaluation checksum differs from the published reference")
    r = read_json(source)
    names = protocol()["tasks"]
    labels = [LABELS[x] for x in manifest["accepted"]]
    prepared = read_json(work / "prepared" / r["prepared"]["release"] / "manifest.json")
    lines = [
        "# Представление четырёх задач ruMTEB через русский язык",
        "",
        f"Поколение языка `{r['language']['generation']}`. "
        "В выпуск входят четыре спецификации, их исходные разметки и общая схема признаков.",
        "",
        "Принятые дополнительные признаки: " + (", ".join(labels) if labels else "нет") + ".",
        "",
        "## Исходные пулы и официальный протокол",
        "",
        "| Бенчмарк | Документы | Запросы | Разработка / контроль | Без релевантных | Случайный порядок |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        t = r["tasks"][name]
        a = r["official_audit"][name]
        lines.append(
            f"| {name} | {prepared['tasks'][name]['documents']} | {t['queries']} | "
            f"{t['splits']['dev']} / {t['control']} | {a['zero_ideal']} | {_v(a['chance_query_macro'],7)} |"
        )
    lines.extend(
        [
            "",
            "У RuBQReranking исходный порядок даёт MAP@1000 = 1, а ID кодируют ответ. "
            "Решения приняты с точным усреднением по перестановкам внутри ничьих. "
            "Каждая таблица рангов сформирована до сопоставления с разметкой. "
            "Официальные оценки с разрешением ничьих по ID сохранены в JSON. "
            "Проверка на pytrec_eval охватывает все опубликованные списки reranking и полный корпус "
            "для одного запроса каждой retrieval-задачи.",
            "",
        ]
    )
    for n, s in r["retrieval_shortlists"].items():
        lines.append(
            f"- {n}. В замороженном списке BM25 из 100 документов средний Recall@100 "
            f"равен {_v(s['recall_at_100'])}, при усреднении ничьих {_v(s['tie_neutral_recall_at_100'])}. "
            f"Вне списка остались {s['positive_documents_outside']} из {s['positive_documents']} "
            "релевантных пар. Оценки retrieval вычислены по всему допустимому корпусу."
        )
    mir = r["tasks"]["MIRACLReranking"]
    lines.extend(
        [
            "",
            f"В MIRACLReranking для {mir['achievable']} запросов с достижимым релевантным "
            f"документом BM25 даёт {_v(mir['full_ranking']['bm25']['reachable'])}. "
            f"На всех {mir['queries']} запросах результат равен {_v(mir['full_ranking']['bm25']['neutral'])}.",
            "",
            "## Решения по общему набору",
            "",
            "| Назначение | Правило | Решение |",
            "|---|---|---|",
        ]
    )
    for k, status in r["decisions"].items():
        category = "Ранжирование" if k in r["development"]["selected"] else "Трудность"
        lines.append(f"| {category} | {LABELS[k]} | **{LABELS[status]}** |")
    lines.extend(
        [
            "",
            f"Всего {r['primary_comparisons']} первичных сравнений. Интервалы учитывают группы "
            "повторяющихся вопросов и поправку Бонферрони на обе стороны. Для включения требуется "
            "положительная нижняя граница во всех четырёх задачах и у каждого обязательного контроля.",
            "",
            "## Ранжирование документов",
            "",
            "Разность штатной метрики на контрольных запросах. Положительный эффект означает улучшение.",
            "",
            "| Кандидат / сравнение | " + " | ".join(names) + " |",
            "|---|" + "---:|" * len(names),
        ]
    )
    first = r["tasks"][names[0]]
    for k, entry in first["rank"].items():
        for ref in entry["comparisons"]:
            values = [_effect(r["tasks"][n]["rank"][k]["comparisons"][ref]["effect"]) for n in names]
            lines.append(f"| {entry['variant']} / {ref} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "### Проверка покрытия на разработочных запросах",
            "",
            "Указаны число запросов с доступным признаком и число запросов, где изменилась метрика "
            "относительно предыдущего лексического этапа. В обоих случаях знаменатель включает "
            "всю разработочную часть.",
            "",
            "| Этап | " + " | ".join(names) + " |",
            "|---|" + "---:|" * len(names),
        ]
    )
    for k in first["rank"]:
        cells = []
        for n in names:
            d = r["development"]["diagnostics"][n][k]
            cells.append(f"{d['eligible']} / {d['total']}, изменено {d['changed_metric']}")
        lines.append("| " + LABELS[k] + " | " + " | ".join(cells) + " |")
    diagnosis = r["development"]["reranking_diagnostics"]
    lines.extend(
        [
            "",
            "### Две проверки способа использования лемм",
            "",
            "На разработочных запросах двух задач с готовыми пулами сохранены насыщение TF "
            "и нормировка длины BM25. В первом опыте словоформы заменены леммами, во втором "
            "добавлен IDF языка с поправкой на число наблюдений отдельной леммы.",
            "",
            "| Бенчмарк | Запросы | BM25 форм | TF-IDF языка | BM25 лемм | BM25 лемм с IDF языка |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for n, s in diagnosis["tasks"].items():
        means = s["mean"]
        lines.append(
            f"| {n} | {s['queries']} | "
            + " | ".join(
                _v(means[k]) for k in ("form_bm25", "published_tfidf", "lemma_bm25_B", "lemma_bm25_B_L")
            )
            + " |"
        )
    lines.append(
        "\nЭти варианты оценены на разработке. Их перенос на независимые запросы "
        "и на полный поиск требует отдельного эксперимента."
    )
    lines.extend(
        [
            "",
            "## Трудность запроса для энкодеров",
            "",
            "Показано снижение средней абсолютной ошибки позапросной метрики трёх моделей. "
            "Линейная диагностика с фиксированной регуляризацией обучена на разработочных группах. "
            "Фон учитывает размеры пула, длины текстов, число релевантных и результат BM25. "
            "Для списков без релевантных результат равен нулю по определению.",
            "",
            "| Признаки | " + " | ".join(names) + " |",
            "|---|" + "---:|" * len(names),
        ]
    )
    for k in first["difficulty"]:
        lines.append(
            "| "
            + LABELS[k]
            + " | "
            + " | ".join(_effect(r["tasks"][n]["difficulty"][k]["effect"]) for n in names)
            + " |"
        )
        if "extra_comparator" in first["difficulty"][k]:
            lines.append(
                "| Синсеты сверх лексических контрастов | "
                + " | ".join(
                    _effect(r["tasks"][n]["difficulty"][k]["extra_comparator"]["effect"]) for n in names
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "### Измеренные оценки трёх моделей",
            "",
            "Полные срезы, нейтральная обработка ничьих. Для RuBQReranking используется MAP@1000, "
            "для остальных трёх задач — nDCG@10. Запуски локальные, с зафиксированными версиями, "
            "пулингом, префиксами и предельной длиной каждого энкодера.",
            "",
            "| Энкодер | " + " | ".join(names) + " |",
            "|---|" + "---:|" * len(names),
        ]
    )
    for model in first["encoder_quality"]:
        lines.append(
            f"| {model} | "
            + " | ".join(_v(r["tasks"][n]["encoder_quality"][model]["full"]) for n in names)
            + " |"
        )
    evidence = read_json(work / "model_validation" / "active.json")
    if not evidence or _hash(evidence) != r["model_control_sha256"]:
        raise ValueError("Encoder evidence differs from the sealed evaluation")
    lines.extend(["", "### Численная проверка измерений", "",
                  "Для каждого энкодера на небольших списках дополнительно пересчитаны косинусы "
                  "на CPU в FP32. В выборку целенаправленно включены близкие пары и точные повторы. "
                  "Доли в этой таблице характеризуют только проверенные списки.", "",
                  "| Энкодер | Списки | Макс. расхождение косинуса | Изменения порядка при разности ≤ 0,001 |",
                  "|---|---:|---:|---:|"])
    for model,run in evidence["models"].items():
        audit = run["near_tie_audit"]
        lines.append(f"| {model} | {audit['queries']} | {_v(audit['max_abs_cosine_error'],6)} | "
                     f"{audit['close_changed']} / {audit['close_pairs']} |")
    lines.extend(
        [
            "",
            "## Геометрия и чувствительность",
            "",
            "Для 24 вопросов каждой задачи сопоставлены матрицы косинусов кандидатов по леммам "
            "и по энкодеру. Использованы центрированное выравнивание ядер с поправкой на смещение "
            "(CKA) и перестановка соответствий документов. Этот результат служит диагностикой. "
            "В первичную проверку входят только ошибки ранжирования и оценки трудности.",
            "",
            "| Бенчмарк | Энкодер | Измерено | CKA | После перестановки |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for n in names:
        for model, d in r["geometry"][n].items():
            lines.append(
                f"| {n} | {model} | {d['covered']}/24 | {_v(d['mean_cka'])} | {_v(d['mean_permuted'])} |"
            )
    lines.extend(
        [
            "",
            "Срез покрывает два семейства задач и три энкодера. "
            "При обучении E5 использовались тренировочные данные MIRACL, а в отборе трудных "
            "примеров MIRACL участвовали модели семейства E5. "
            "Эффекты показывают свойства "
            "этих четырёх протоколов. Связь описания задачи с качеством новых моделей будет "
            "проверяться отдельно при построении оператора F. "
            "[Состав выборки E5](https://huggingface.co/intfloat/multilingual-e5-small#training-details) · "
            "[Отбор документов MIRACL](https://huggingface.co/datasets/mteb/MIRACLRetrievalHardNegatives)",
            "",
            f"[Полный JSON]({os.path.relpath(source,directory).replace(os.sep,'/')}) · "
            "[Манифест представлений](manifest.json)",
            "",
        ]
    )
    target = directory / "report.md"
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=directory, delete=False) as f:
        f.write("\n".join(lines))
    os.replace(f.name, target)
    return {"report": str(target), "analysis": str(source), "release": directory.name}
