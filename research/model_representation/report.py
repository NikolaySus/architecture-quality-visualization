"""Render the registered G/W comparison, including descriptive checks on model order."""

from itertools import combinations
from math import sqrt
from statistics import fmean

from .comparison import BASE


NAMES = {
    "blocks": "Число параметров блоков, M02",
    "params": "Число активных параметров",
    "flops": "FLOPs при 128 токенах, M03",
    "l2": "Общая L2-норма всех активных весов",
    "layer_l2": "Сумма L2-норм весов линейных слоёв, M70",
    "graph": "Токенизация G",
    "weights": "Словарные контрасты W",
    "static": "G и W без прохода энкодера",
    "near": "Контрасты внутри сцен",
    "far": "Контрасты между сценами",
    "functional": "G и W с откликами на двух типах контрастов",
    "task_only": "BM25 задачи",
    "ridge_baseline": "Регрессия по базовым признакам",
    "ridge_with_graph": "Регрессия с G",
    "ridge_with_weights": "Регрессия с W",
    "ridge_static_joint": "Регрессия с G и W",
    "ridge_with_probes": "Регрессия с G, W и откликами",
}


def _number(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def _sign(x):
    return int(x > 0) - int(x < 0)


def _verdict(bounds):
    if bounds is None:
        return "Недостаточно семейств для интервала"
    if bounds[0] > 0:
        return "Подтверждён выигрыш"
    if bounds[1] < 0:
        return "Подтверждено ухудшение"
    return "Направление неопределённо"


def _tau(actual, scores):
    signs = [(_sign(a-b), _sign(c-d)) for (a,c), (b,d) in combinations(zip(actual, scores, strict=True), 2)]
    scale = sqrt(sum(x*x for x,_ in signs) * sum(y*y for _,y in signs))
    return sum(x*y for x,y in signs) / scale if scale else 0.


def _reversals(models, left, right, score):
    observed = predicted = matched = eligible = 0
    for a, b in combinations(models, 2):
        u, v = (_sign(task[a]["actual"]-task[b]["actual"]) for task in (left,right))
        if not u or not v:
            continue
        eligible += 1
        x, y = (_sign(task[a][score]-task[b][score]) for task in (left,right))
        observed += u != v
        predicted += x*y < 0
        matched += u != v and u == x and v == y
    return eligible, observed, predicted, matched


def render(result):
    """Summaries are descriptive except for the two pre-registered macro-Kendall differences."""
    models = result["ids"]
    rank = result["rank"]
    order = ("MIRACLRetrievalHardNegatives.v2", "RuBQRetrieval", "MIRACLReranking", "RuBQReranking")
    tasks = sorted(result["task_moments"], key=lambda t: (order.index(t) if t in order else len(order), t))
    best = max(rank["macro_tau"][k] for k in BASE)
    leaders = ", ".join(NAMES[k] for k in BASE if rank["macro_tau"][k] == best)
    lines = [
        "# Представления архитектуры и весов энкодеров",
        "",
        f"Проверены {len(models)} моделей и {rank['families']} групп происхождения на четырёх русских задачах. "
        "Фактическое качество взято из опубликованных результатов конкретных ревизий моделей. "
        "Для RuBQReranking взят опубликованный MAP, для остальных задач — nDCG@10. "
        "Все абсолютные показатели качества приведены в шкале 0–1.",
        "",
        "## Два основных сравнения",
        "",
        "Для каждой задачи вычислен коэффициент ранговой корреляции Кендалла τ-b между прогнозами "
        "и результатами моделей. Четыре коэффициента усреднены с равными весами задач. "
        f"Лучший базовый результат составил {_number(best)} ({leaders}). "
        "Выигрыш ниже — разность относительно этого результата.",
        "",
        "| Представление | Среднее τ-b | Выигрыш | Интервал выигрыша | Вывод |",
        "|---|---:|---:|---|---|",
    ]
    for name in ("static", "functional"):
        effect = rank["main"][name]
        bounds = effect["interval"]
        interval = "…".join(_number(x) for x in bounds) if bounds is not None else "—"
        lines.append(f"| {NAMES[name]} | {_number(rank['macro_tau'][name])} | {_number(effect['gain'])} "
                     f"| {interval} | {_verdict(bounds)} |")
    lines += [
        "",
        f"Протокол задаёт 6 000 парных бутстреп-выборок по группам происхождения моделей. "
        f"Пригодны {rank['retained_bootstraps']} выборок с двумя или более различными моделями. "
        "В каждом повторе одновременно переносятся результаты всех задач и заново выбирается сильнейшая "
        "базовая оценка. Для двух сравнений применена двусторонняя поправка Бонферрони с семейным уровнем "
        "ошибки 5 %. Интервалы условны относительно этого набора задач и принятого описания родства моделей.",
        "",
        "## Что измеряют представления",
        "",
        "Граф описывает преобразование текста в вектор, токенизацию с префиксом роли, слои внимания и FFN, "
        "границу контекста, pooling и нормализацию. Каждый параметр привязан к входу конкретной операции. "
        "Базовые измерения из обзора методов адаптированы к энкодерам. M02 считает параметры блоков, "
        "M03 оценивает затраты матричных произведений для одного входа длиной 128 токенов, "
        "вариант M70 суммирует нормы весовых матриц линейных слоёв. Дополнительно проверены общая L2-норма "
        "и число всех активных параметров. Для пяти базовых показателей заранее принято направление «больше — лучше».",
        "",
        "В статическом варианте G оценивается по обратному числу субтокенов для слов фиксированного набора "
        "русских текстов, W — по геометрии строк входной таблицы эмбеддингов на 24 словарных тройках. "
        "Учитываются согласованные соответствия между словарём и строками весов. "
        "В функциональном варианте энкодер дополнительно обрабатывает одни и те же 36 троек. "
        "Внутри сцены проверяется отличие близкого по форме, изменённого по смыслу предложения. "
        "Для сравнения между сценами используется конкурент, выбранный по пересечению символьных триграмм. "
        "Веса двух видов отклика в прогнозе зависят от BM25 на вопросах задачи. "
        "Все эти правила фиксированы до открытия целевых баллов данного эксперимента.",
        "",
        "## Ранжирование по задачам",
        "",
        "В ячейке приведены τ-b Кендалла и ρ Спирмена. Константному признаку протокол присваивает нулевой "
        "балл ранжирования. Базовые величины у моделей измерены в разных физических шкалах и сравниваются "
        "по порядку моделей.",
        "",
        "| Признак или прогноз | " + " | ".join(tasks) + " | Среднее τ-b |",
        "|---|" + "---:|" * (len(tasks)+1),
    ]
    for name in (*BASE, "graph", "weights", "static", "near", "far", "functional"):
        macro = rank["macro_tau"][name]
        cells = []
        for task in tasks:
            v = rank["task"][task][name]
            cells.append(f"{_number(v['tau_b'])} / {_number(v['spearman'])}"
                         + (" (константа)" if v["distinct"] == 1 else ""))
        lines.append("| " + " | ".join([NAMES[name], *cells, _number(macro)]) + " |")
    lines += [
        "",
        "## Абсолютная ошибка прогноза",
        "",
        "Для каждой модели сравниваются прогноз и наблюдаемая метрика всего бенчмарка. "
        "MAE усредняется сначала внутри каждой группы происхождения и затем поровну между группами. "
        "Последний столбец усредняет четыре задачи. Число параметров, FLOPs и норму можно сопоставить "
        "с метрикой качества через вспомогательную регрессию. Для её проверки откладывается по одному "
        "целому семейству на всех задачах. Признаки и коэффициенты масштабирования регрессии оцениваются "
        "по остальным моделям. Регрессия служит отдельной диагностикой.",
        "",
        "| Прогноз | " + " | ".join(tasks) + " | Средняя MAE |",
        "|---|" + "---:|"*(len(tasks)+1),
    ]
    for name in ("task_only", "near", "far", "static", "functional", "ridge_baseline", "ridge_with_graph",
                 "ridge_with_weights", "ridge_static_joint", "ridge_with_probes"):
        values = [result["errors"][t][name]["family_mae"] for t in tasks]
        lines.append("| " + " | ".join([NAMES[name], *map(_number, values), _number(fmean(values))]) + " |")
    lines += [
        "",
        "## Модели с одинаковыми размерами блоков",
        "",
        "Сгруппированы энкодеры с одинаковыми скрытой шириной, числом голов внимания, числом блоков и "
        "внутренней шириной FFN. Токенизация, корпус предобучения, контекст, pooling, словарь и веса "
        "внутри такой группы могут различаться. В расчёт входят пары с различным фактическим результатом. "
        "Правильный прогноз получает 1, ничья — ½, неверный — 0.",
        "",
        "| Задача | Пар | Блоки | Токенизация G | Контрасты W | Статический G и W | С откликами |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in tasks:
        tab = result["same_block_dimensions"][t]
        keys = ("blocks", "graph", "weights", "static", "functional")
        cells = [_number(tab[k]["fraction_correct_ties_half"]) for k in keys]
        lines.append("| " + " | ".join([t, str(tab["blocks"]["pairs"]), *cells]) + " |")
    if "matched_graph" in result:
        lines += [
            "",
            "Дополнительно сравнивались чекпойнты с совпадающей хеш-суммой полного G, включая "
            "токенизацию, роль, pooling, формы тензоров и общие параметры. Учитываются только пары с различным "
            "измеренным качеством. Нулевое число пар оставляет вопрос о пользе W при фиксированном графе открытым.",
            "",
            "| Задача | Пар с одинаковым G | Контрасты W | Статический G и W | С откликами |",
            "|---|---:|---:|---:|---:|",
        ]
        for t in tasks:
            tab = result["matched_graph"][t]
            cells = [_number(tab[k]["fraction_correct_ties_half"]) for k in ("weights", "static", "functional")]
            lines.append("| " + " | ".join([t, str(tab["blocks"]["pairs"]), *cells]) + " |")
    lines += [
        "",
        "## Смена порядка моделей между задачами",
        "",
        "Сравнивается одна и та же пара моделей на двух задачах с различными фактическими баллами. "
        "Для попадания прогноз должен сменить порядок и верно указать лучшую модель на обеих задачах. "
        "Статический сигнал задаёт общий порядок. У функционального прогноза вклад сходства внутри "
        "и между сценами меняется с задачей. Это описательная проверка.",
        "",
        "| Две задачи | Сравнимых пар | Смен порядка в данных | Смен в функциональном прогнозе | Верных смен |",
        "|---|---:|---:|---:|---:|",
    ]
    for a,b in combinations(tasks, 2):
        counts = _reversals(models, result["predictions"][a], result["predictions"][b], "functional")
        lines.append("| " + " | ".join([f"{a} и {b}", *map(str, counts)]) + " |")
    lines += [
        "",
        "## Чувствительность к составу панели",
        "",
        "При исключении одного семейства на оставшейся панели также заново выбирается лучший базовый "
        "показатель. Таблица показывает диапазон выигрыша τ-b по всем исключениям.",
        "",
        "| Представление | Минимум | Максимум |",
        "|---|---:|---:|",
    ]
    for name in ("static", "functional"):
        effect = rank["main"][name]
        values = list(effect["without_family"].values())
        lines.append(f"| {NAMES[name]} | {_number(min(values))} | {_number(max(values))} |")
    if result.get("new_lineages") is not None:
        sub = result["new_lineages"]
        lines += [
            "",
            "После исключения семейств ранее изученных ruBERT-tiny2, multilingual-e5-small и "
            f"paraphrase-multilingual-MiniLM осталось {len(sub['ids'])} моделей. Описательный пересчёт "
            "сопоставляет два признака с лучшей базовой оценкой внутри этого уменьшенного состава.",
            "",
            "| Представление | Среднее τ-b на остальных семействах | Выигрыш |",
            "|---|---:|---:|",
        ]
        for k in ("static", "functional"):
            lines.append(f"| {NAMES[k]} | {_number(sub['macro_tau'][k])} | {_number(sub['main'][k]['gain'])} |")
    if result.get("recipe_sensitivity") is not None:
        sub = result["recipe_sensitivity"]
        lines += [
            "",
            "В исторической конфигурации двух энкодеров sdadas остаётся неопределённость в ролевых префиксах. "
            f"После их исключения в описательной проверке остаётся {len(sub['ids'])} моделей. Основное сравнение "
            "выше использует весь заранее объявленный состав.",
            "",
            "| Представление | Среднее τ-b после исключения двух моделей sdadas | Выигрыш |",
            "|---|---:|---:|",
        ]
        for k in ("static", "functional"):
            lines.append(f"| {NAMES[k]} | {_number(sub['macro_tau'][k])} | {_number(sub['main'][k]['gain'])} |")
    if result.get("russian_reference") is not None:
        sub = result["russian_reference"]
        lines += ["", "Отдельно выделены три русскоязычных энкодера и три многоязычных E5/MiniLM с русским "
                  "языком. В этой группе меньше различий в способности токенизировать русский текст. "
                  f"В группе {sub['families']} семейства, поэтому показатели описательные.",
                  "", "| Задача | Лучший базовый τ-b | Статический G/W | С откликами |",
                  "|---|---:|---:|---:|"]
        for t in tasks:
            score = sub["task"][t]
            values = [max(score[k]["tau_b"] for k in BASE), score["static"]["tau_b"], score["functional"]["tau_b"]]
            lines.append("| " + " | ".join([t, *map(_number, values)]) + " |")
    if "exposure" in result:
        lines += [
            "",
            "Карточки ряда моделей указывают использование исследуемых задач при обучении. Таблица "
            "повторяет описательное сравнение после исключения таких моделей отдельно по каждой задаче. "
            "Отсутствие отметки оставляет пересечение обучающих данных неизвестным.",
            "",
            "| Задача | Моделей осталось | Исключено по отметке | Лучший базовый τ-b | Статический τ-b | С откликами τ-b |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for t in tasks:
            kept = [m for m in models if t not in (result["exposure"].get(m) or ())]
            vals = []
            if len(kept) >= 2:
                actual = [result["predictions"][t][m]["actual"] for m in kept]
                baseline = max(_tau(actual, [result["signals"][m][k] for m in kept]) for k in BASE)
                vals = [baseline, *(_tau(actual, [result["predictions"][t][m][k] for m in kept])
                                    for k in ("static","functional"))]
            lines.append("| " + " | ".join([t, str(len(kept)), str(len(models)-len(kept)),
                                             *map(_number, vals or [None]*3)]) + " |")
    if "ndcg_sensitivity" in result:
        gain = result["ndcg_sensitivity"]["gain"]
        lines += ["", "## Совместимость исторических метрик", "",
                  "В RuBQReranking сверены все 1 551 вопрос и 37 447 предъявлений кандидатов, включая порядок "
                  "и разметку. Максимальная длина списка равна 29, поэтому отсечение на 1000 охватывает весь "
                  "список. Исторический MAP использовал sklearn AP с группировкой одинаковых оценок. "
                  "Ранговый MAP@1000 зависит от порядка внутри ничьей. В 17 вопросах один и тот же текст "
                  "входит и в положительные, и в отрицательные примеры. Точный пересчёт при другом "
                  "правиле ничьих потребовал бы индивидуальных оценок кандидатов.",
                  "", "На трёх задачах nDCG@10 выигрыш среднего τ-b относительно сильнейшего базового "
                  f"метода составил {_number(gain['static'])} у статического G/W и "
                  f"{_number(gain['functional'])} у варианта с откликами. "
                  "Это описательная проверка чувствительности к выбору метрики."]
    lines += [
        "",
        "Панель ограничена доступными моделями поддерживаемой архитектуры. На уровне общего ранга каждая "
        "модель входит отдельно, поэтому многочисленные варианты одного семейства могут сильнее повлиять "
        "на точечный коэффициент. Три локальных энкодера и часть агрегатов были известны из предыдущих "
        "экспериментов. Ни одна из четырёх задач не является новой задачей для проекта. "
        "Выводы о других архитектурах и бенчмарках требуют отдельной проверки.",
        "",
        "Значения сигналов, индивидуальные ошибки и прогнозы доступны для каждой модели и задачи. "
        "[Данные выпуска](results.json)",
        "",
    ]
    return "\n".join(lines)
