"""Human-readable companion to the complete, machine-readable enrichment report."""

import os
from tempfile import NamedTemporaryFile


def _n(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def _experiment(stage, result):
    m = result.get("metrics", {})
    if stage == "0":
        return f"{m.get('controls',0)} троек", None, None, None
    if stage == "1":
        test = m.get("global_test", {})
        scores = test.get("macro_MAP", {})
        return f"{test.get('queries',0)} запросов", scores.get("binary_form"), scores.get(m.get("selected")), test.get("ci95")
    if stage == "3":
        test = m.get("test", {})
        return f"{test.get('pairs',0)} пар", test.get("baseline"), test.get("rho"), test.get("ci95")
    test = m.get("test", {})
    overall = test.get("overall", {})
    return f"{overall.get('items',0)} " + ("троек" if stage == "2" else "документов"), test.get("baseline"), test.get("combined"), overall.get("ci")


def write_report(path, report):
    probes = report["probe_comparison"]
    stages = report["stages"]
    lines = ["# Обогащение тензора русского языка", "",
             f"Поколение `{report['generation']}`. Общий банк содержит {probes['triplets']} троек. "
             "Сначала зафиксированы тексты проб и разбиение, затем получены отклики энкодеров.",
             "", "## Независимые языковые проверки", "",
             "| Этап | Первичная проверка | Решение | Область | Подробный отчёт |",
             "|---:|---|---|---|---|"]
    decisions = {"accept": "Включить", "inconclusive": "Польза не подтверждена",
                 "reject": "Отклонить", "baseline": "Контроль воспроизведён"}
    for stage, res in stages.items():
        label = report["protocol"]["stages"].get(stage, {}).get("primary", "Исходный профиль UD")
        link = "../" + report["packages"][stage].replace("\\", "/") + "/build-result.json"
        scope = res.get("scope", "—")
        lines.append(f"| {stage} | {label} | {decisions[res['decision']]} | {scope} | [JSON]({link}) |")
    lines.extend(["", "### Эффект на контрольных выборках", "",
                  "| Этап | Единицы проверки | Базовый результат | С обогащением | Интервал разности |",
                  "|---|---|---:|---:|---|"])
    for stage in ("1","2","3","4"):
        units, previous, current, ci = _experiment(stage, stages[stage])
        interval = "—" if not ci else f"[{_n(ci[0],4)}, {_n(ci[1],4)}]"
        lines.append(f"| {stage} | {units} | {_n(previous,4)} | {_n(current,4)} | {interval} |")
    frequency = stages["1"].get("metrics", {})
    isolate = frequency.get("frequency_effect_same_representation")
    if isolate:
        comp = isolate["comparator"]
        score = frequency["global_test"]["macro_MAP"][comp]
        lo, hi = isolate["ci95"]
        lines.extend(["", f"На MASSIVE двоичный поиск по словоформам — исходная точка первой строки. "
                      f"На тех же запросах и при той же лемматизации двоичный поиск даёт MAP {_n(score,4)}. "
                      f"Отдельный выигрыш от частотного взвешивания составляет {_n(isolate['delta'],4)}, "
                      f"парный 95%-й интервал [{_n(lo,4)}, {_n(hi,4)}]."])
    alternate = stages["2"].get("metrics", {}).get("dev_only_context_idf", {}).get("gain_over_initial")
    if alternate and alternate["gain"] is not None:
        lines.extend(["", f"На {alternate['items']} разработочных тройках альтернативное взвешивание "
                      f"синтаксического контекста по IDF изменило результат ещё на {_n(alternate['gain'],4)} "
                      "относительно первоначального варианта."])
    windows = stages["3"].get("metrics", {})
    if windows.get("common"):
        c = windows["common"]
        lines.extend(["", f"У окон {windows['selected']} на общем покрытии RUSSE отдельно от базового профиля "
                      f"ρ = {_n(c.get('alone'),4)}. Контроль включает {c.get('word_groups',0)} групп слов, "
                      f"в крупнейшей {c.get('largest_group',0)} пар. Проверка использует собственное "
                      "разбиение опубликованных пар RUSSE HJ по непересекающимся группам слов."])
    roles = stages["4"].get("metrics", {})
    boot = roles.get("test", {}).get("document_bootstrap_95")
    if boot:
        lo, hi = boot["ci"]
        lines.extend(["", f"Для ролей описательный бутстрэп по {boot['documents']} документам дал "
                      f"интервал разности [{_n(lo,4)}, {_n(hi,4)}]. Правило принятия требует "
                      "не менее 20 независимых документов для информативного первичного интервала."])
    check = report["window_ruwordnet"]
    if check["status"] == "ok":
        matched = check["matched"]
        scores = matched["win_rate_half_ties"]
        lo, hi = matched["paired_gain_ci"]["combined"]
        lines.extend(["", "### Дополнительная проверка окон на RuWordNet", "",
                      f"Оконный профиль {check['window_metric']} выбран на разработочной части RUSSE. "
                      f"Из {check['controls']} контрольных троек RuWordNet покрыты {check['covered_triplets']}. "
                      f"На этом общем наборе доля предпочтений для исходного профиля UD равна "
                      f"{_n(scores['directed_ud'],4)}, для окон {_n(scores['window'],4)}, "
                      f"после смешивания {_n(scores['combined'],4)}. "
                      f"Парный 95%-й интервал разности смеси с исходным профилем "
                      f"[{_n(lo,4)}, {_n(hi,4)}]. Группировка по первой лексеме допускает "
                      "повторение лексем-кандидатов между группами."])
    else:
        lines.extend(["", f"Дополнительная проверка окон на RuWordNet недоступна. {check['reason']}"])
    lines.extend(["", "После исправлений извлечения признаков и сглаживания контрольные расчёты повторили "
                  "на тех же данных. Выбор вариантов опирался на разработочные выборки. Независимая "
                  "репликация потребует новых контрольных данных."])
    lines.extend(["", "## Сравнение каналов на закрытой части общего банка", "",
                  "Доля предпочтений учитывает ничью как половину. При отсутствии признака сочетание "
                  "возвращает результат предыдущего варианта. Столбцы сравниваются на одних и тех же тройках.",
                  "", "| Канал | Охват | Предыдущий, весь / общий | Отдельно, общий | Вместе, весь / общий |",
                  "|---|---:|---:|---:|---:|"])
    metrics = probes["metrics"]["control"]
    for s in ("1", "2", "3", "4"):
        prev, alone, both = (metrics[f"{s}_{k}"] for k in ("previous", "alone", "combined"))
        def win(entry, scope):
            return _n(entry[scope]["wins_half_ties"])
        lines.append(f"| {s} | {alone['full']['covered']}/{alone['full']['n']} | "
                     f"{win(prev,'full')} / {win(prev,'matched_stage')} | {win(alone,'matched_stage')} | "
                     f"{win(both,'full')} / {win(both,'matched_stage')} |")
    lines.extend(["", "## Отклики моделей по явлениям", "",
                  "В ячейке указаны число троек, средняя разность косинусных сходств и доля предпочтений "
                  "эталонному варианту с половинным весом ничьих. Для отдельных явлений выборка мала.",
                  ""])
    models = sorted(probes["model_profiles"]["control"])
    lines.extend(["| Явление | " + " | ".join(models) + " |", "|---|" + "---:|" * len(models)])
    for partition, measurements in sorted(probes["model_profiles"].items()):
        if not partition.startswith("control/"):
            continue
        values = [f"{d['covered']} · {_n(d['mean_margin'])} · {_n(d['wins_half_ties'])}"
                  for d in (measurements[model] for model in models)]
        lines.append("| " + partition.split("/", 1)[1] + " | " + " | ".join(values) + " |")
    lines.extend(["", "У каждого явления три контрольные тройки. В примерах с перестановкой участников "
                  "падежные формы также меняются. Положительный отступ может объясняться совпадением "
                  "словоформ. Для интерпретации используйте буквальный контроль и согласие с моделями "
                  "на общем покрытии, приведённое для каждого канала в JSON."])
    lines.extend(["", "### Сходство с ранжированием энкодеров", "",
                  "Корреляция Спирмена между разностями сходств на всех контрольных тройках.", "",
                  "| Энкодер | Число троек | Буквальный фон | После включения принятых каналов |",
                  "|---|---:|---:|---:|"])
    for model in models:
        before = metrics["baseline"]["models"][model]
        after = metrics["final"]["models"][model]
        lines.append(f"| {model} | {after['n']} | {_n(before['spearman'])} | {_n(after['spearman'])} |")
    before = metrics["baseline"]["full"]["wins_half_ties"]
    after = metrics["final"]["full"]["wins_half_ties"]
    lines.extend(["", f"Доля предпочтений эталонному тексту с половинным весом ничьих составила "
                  f"{_n(before)} для фона и {_n(after)} для итогового набора."])
    lines.extend(["", "## Вклад каждого канала", "",
                  "Число — изменение доли предпочтений на всех контрольных тройках после отключения канала.",
                  "", "| Отключённый канал | В принятом наборе | Среди всех исследуемых вариантов |",
                  "|---:|---:|---:|"])
    for s in ("1","2","3","4"):
        def delta(full, reduced):
            return metrics[reduced]["full"]["wins_half_ties"] - metrics[full]["full"]["wins_half_ties"]
        lines.append(f"| {s} | {_n(delta('final',f'without_{s}'))} | "
                     f"{_n(delta('all_candidates',f'all_candidates_without_{s}'))} |")
    lines.extend(["", "Корреляции с каждым энкодером, исходные отступы, интервалы и знаменатели "
                  f"доступны в [полном отчёте]({path.stem}.json). "
                  "Банк проверяет языковые явления. Для переноса этих результатов на четыре метрики "
                  "ruMTEB потребуется отдельный эксперимент.", ""])
    payload = "\n".join(lines)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as f:
        f.write(payload)
    os.replace(f.name, path)
