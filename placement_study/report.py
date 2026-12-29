"""Offline export of the locally frozen packet experiment. Standard library only."""
import argparse
import csv
from fractions import Fraction as F
from hashlib import sha256
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


BASE = Path(__file__).resolve().parent
METRICS_SHA = "b1a9963c01bfea249f449408720103a9b4170ddc7528118fca23839aaeb81fc1"
PREDICTIONS_SHA = "e39a0450deec4982821b29a826170c23bb278f11b9f6bd57723751ac4c55a47b"
SOURCES = ("dsads", "mhealth")
RECEIVERS = ("hard", "likelihood", "site", "pooled", "factor", "forest")
ENCODERS = ("aligned", "unordered", "rms", "step", "l2", "pitch", "dynamic", "posture",
            "activity", "joint", "invariant")
POOLED = ("oracle_single", "oracle_codes", "oracle_history")
METHODS = ("roster", "single", "known", *RECEIVERS, *ENCODERS, *POOLED, "oracle_user",
           "oracle_named_user", "history4", "history16", "chronological", "map_reset",
           "map_reset_oracle")
MARGIN = F(1, 200)
CHECKS = {
    "oracle": (MARGIN, ("oracle_single",)),
    "single": (MARGIN, ("single",)),
    "oracle_by_subject": (F(0), ("oracle_user",)),
    "oracle_all_codes": (F(0), ("oracle_codes",)),
    "encoder": (MARGIN, ENCODERS),
    "receiver": (MARGIN, RECEIVERS),
}
GRID = (0, 5, 10, 15, 20, 25, 50, 100)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def close(x, y):
    return isclose(float(x), float(y), abs_tol=1e-10, rel_tol=0.)


def verdicts(values):
    return {name: all(values["roster"]-values[k] > threshold for k in group)
            for name, (threshold, group) in CHECKS.items()}


def validate_sensitivity(a, cert):
    gain = a["roster"] - a["oracle_single"]
    cost = a["roster"] - a["map_reset"]
    require(cost > 0 and F(cert["initial_gain"]) == gain and F(cert["reset_cost"]) == cost,
            "Incorrect initial gain or reset cost")
    if gain > 0:
        require(F(cert["strict_until"]) == gain/cost and close(cert["strict_until_decimal"], gain/cost),
                "Incorrect break-even probability")
    else:
        require(cert["strict_until"] is None and cert["strict_until_decimal"] is None,
                "No positive range of gains")
    for r in GRID:
        require(close(cert["reset_grid_pp"][str(r)], 100*gain-r*cost), "Incorrect reset grid")
    bound = gain - cost/10 - F(2, 100)
    require(F(cert["lower_example"]) == bound and close(cert["lower_example_pp"], 100*bound),
            "Incorrect total variation example")


def validate(data, timing, proof):
    require(set(data) == set(SOURCES) <= set(proof), "Missing or unexpected source")
    for s, count in zip(SOURCES, (8, 10), strict=True):
        doc, cert = data[s], proof[s]
        require(set(doc["accuracy"]) == set(METHODS), "Wrong method list")
        exact = []
        for i in ("0", "1"):
            fold = doc["folds"][i]
            t = timing[f"{s}_{i}"]
            people = fold["people"]
            expected = range(1+count//2, 1+count) if i == "0" else range(1, 1+count//2)
            require(sorted(map(int, people)) == list(expected), "Wrong held-out people")
            require(len(t["predict"]) == len(people) and
                    all(isfinite(x) and x >= 0 for x in (t["fit"], t["total"], *t["predict"])),
                    "Invalid timings")
            require(len(fold["sizes"]) == 2 and min(fold["sizes"]) > 0, "Invalid sizes")
            require(set(fold["oracle_codes"]) == {"roster", *ENCODERS}, "Missing encoder limits")
            rates = {k: F(v) for k, v in fold["exact"].items()}
            require(set(rates) == set(METHODS), "Missing fold scores")
            for k, acc in rates.items():
                require(0 <= acc <= 1 and close(100*acc, fold["accuracy"][k]), "Invalid fold rate")
                if k not in POOLED:
                    mean = sum(person[k] for person in people.values()) / len(people)
                    require(close(100*acc, mean), "Person-weighted mean mismatch")
            require(close(max(fold["oracle_codes"].values()), 100*rates["oracle_codes"]) and
                    close(fold["oracle_codes"]["roster"], 100*rates["oracle_single"]),
                    "Inconsistent single-packet limits")
            exact.append(rates)
        a = {k: (exact[0][k]+exact[1][k])/2 for k in METHODS}
        for k, rate in a.items():
            gain = a["roster"]-rate
            require(close(doc["accuracy"][k], 100*rate) and close(doc["gain"][k], 100*gain)
                    and F(doc["exact_delta"][k]) == gain, "Incorrect overall score")
        require(set(cert["accuracy"]) == set(METHODS), "Incomplete independent audit coverage")
        require(all(a[k] == F(v) for k, v in cert["accuracy"].items()), "Exact audit mismatch")
        require(verdicts(a) == doc["checks"], "Threshold verdict mismatch")
        validate_sensitivity(a, cert["sensitivity"])


def read(root=BASE/"results"):
    raw = (root/"metrics.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == METRICS_SHA,
            "Metrics changed. Reassess the study-specific interpretation and replay record.")
    inputs = (json.loads(raw), json.loads((root/"timing.json").read_bytes()),
              json.loads((root/"exact.json").read_bytes()))
    validate(*inputs)
    return inputs


def exact_rate(doc, method, direction=None):
    if direction is not None:
        return F(doc["folds"][direction]["exact"][method])
    return sum(exact_rate(doc, method, i) for i in ("0", "1"))/2


def delta(doc, method, direction=None):
    return exact_rate(doc, "roster", direction) - exact_rate(doc, method, direction)


def records(data, timing):
    for source in SOURCES:
        doc = data[source]
        for direction in (None, "0", "1"):
            idx = ("0", "1") if direction is None else (direction,)
            folds = [doc["folds"][i] for i in idx]
            count = sum(f["queries"] for f in folds)
            is_fold = direction is not None
            size = folds[0]["sizes"] if is_fold else (None, None)
            settings = folds[0]["settings"] if is_fold else (None, None, None)
            t = timing[f"{source}_{direction}"] if is_fold else {}
            levels = [("fold" if is_fold else "corpus", None, None)]
            if is_fold:
                people = sorted(folds[0]["people"], key=int)
                levels += [("person", p, sec) for p, sec in zip(people, t["predict"], strict=True)]
            for scope, who, sec in levels:
                for k in METHODS:
                    if who and k in POOLED:
                        continue
                    if who:
                        a = folds[0]["people"][who]
                        rate, diff = a[k], a["roster"]-a[k]
                        exact, gain = None, None
                    else:
                        exact = exact_rate(doc, k, direction)
                        gain = delta(doc, k, direction)
                        rate, diff = float(100*exact), float(100*gain)
                    limit = None
                    if not who and k in ("roster", *ENCODERS):
                        limit = sum(f["oracle_codes"][k] for f in folds)/len(folds)
                    check, threshold, passed = None, None, None
                    if scope == "corpus":
                        for name, (bound, group) in CHECKS.items():
                            if k in group:
                                check, threshold, passed = name, float(bound*100), gain > bound
                    yield dict(source=source, scope=scope, direction=direction, person=who, method=k,
                               accuracy_pct=rate, error_pct=100-rate, roster_minus_method_pp=diff,
                               accuracy_fraction=exact, delta_fraction=gain,
                               one_packet_limit_for_code_pct=limit, check=check,
                               strict_threshold_pp=threshold, contrast_passed=passed,
                               sign_flip=delta(doc, k, "0")*delta(doc, k, "1") < 0
                               if scope == "corpus" else None,
                               queries=count if not who else None,
                               encoder_bytes=size[0], receiver_bytes=size[1],
                               mix=settings[0], temperature=settings[1], training_objective=settings[2],
                               roster_fit_s=t.get("fit"), study_predict_total_s=t.get("total"),
                               roster_person_batch_s=sec)


def render_csv(data, timing):
    output = StringIO()
    rows = list(records(data, timing))
    writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def fmt(x, digits=2):
    return f"{float(x):.{digits}f}".replace(".", ",").replace("-", "−")


def signed(x, digits=2):
    return ("+" if x > 0 else "") + fmt(x, digits)


def table(header, rows):
    def line(row):
        return "| " + " | ".join(row) + " |"
    return "\n".join([line(header), line(["---"]+["---:"]*(len(header)-1)),
                      *(line(r) for r in rows)])


def gates(data):
    names = ("Предел одного пакета", "Обученный single", "Предел с ID человека",
             "Предел по 12 кодам", "11 других кодировок", "6 других приёмников")
    rows = []
    for label, (check, (bound, group)) in zip(names, CHECKS.items(), strict=True):
        row = [label, "> " + fmt(100*bound, 1)]
        for s in SOURCES:
            doc = data[s]
            k = min(group, key=lambda m: delta(doc, m))
            mark = "да" if doc["checks"][check] else "нет"
            row.append(f"{signed(100*delta(doc,k), 3)} · {mark}")
        rows.append(row)
    return table(["Сравнение", "Порог, п.п.", "DSADS", "MHEALTH"], rows)


def directions(data, timing):
    rows = []
    for s in SOURCES:
        doc = data[s]
        for i in ("0", "1"):
            f = doc["folds"][i]
            t = timing[s+"_"+i]
            users = list(map(int, f["people"]))
            rows.append([s.upper()+" "+i, f"{min(users)}–{max(users)}", str(f["queries"]),
                         fmt(f["accuracy"]["roster"]), fmt(f["accuracy"]["oracle_single"]),
                         signed(100*delta(doc, "oracle_single", i), 3),
                         signed(100*delta(doc, "single", i), 3),
                         " / ".join(map(str, f["sizes"])),
                         fmt(t["fit"], 3)+" / "+fmt(1e6*median(t["predict"]), 1)])
    return table(["Задача", "Тестовые ID", "Запросы", "roster", "Предел", "Δ к пределу",
                  "Δ к single", "Байты", "с / мкс"], rows)


def comparisons(data):
    rows = []
    for k in METHODS:
        row = [f"`{k}`"]
        for s in SOURCES:
            doc = data[s]
            row.extend([fmt(doc["accuracy"][k]), signed(100*delta(doc, k))])
        rows.append(row)
    return table(["Метод или условие", "DSADS, %", "Δ, п.п.", "MHEALTH, %", "Δ, п.п."], rows)


def instability(data, s):
    doc = data[s]
    flips = [k for k in METHODS if delta(doc, k, "0")*delta(doc, k, "1") < 0]
    people = [person for fold in doc["folds"].values() for person in fold["people"].values()]
    wins = [sum(person["roster"] > person[k] for person in people) for k in ("single", "oracle_user")]
    return (f"- {s.upper()} — побед над `single` {wins[0]}/{len(people)}, над пределом с ID "
            f"{wins[1]}/{len(people)}. Смена знака у {len(flips)} из {len(METHODS)-1} разностей "
            f"({', '.join(flips)}).")


def render_md(data, timing, proof):
    sens = {k: proof[k]["sensitivity"] for k in SOURCES}
    grid = table(["Переназначение r"] + [str(x)+"%" for x in GRID],
                 [[s.upper()]+[signed(sens[s]["reset_grid_pp"][str(x)]) for x in GRID] for s in SOURCES])
    m = sens["mhealth"]
    zero = F(m["strict_until"])
    half = (F(m["initial_gain"])-MARGIN)/F(m["reset_cost"])
    return f"""# Три анонимных датчика. Результат проверки

**Основной критерий выполнен на MHEALTH и не выполнен на DSADS.** [Протокол](PROTOCOL.md) требовал успеха на обоих наборах. На MHEALTH правило `roster` с историей превысило точный предел классификации по одному анонимному пакету без ID участника при той же кодировке на {fmt(m["reset_grid_pp"]["0"], 3)} п.п. На DSADS разность равна {signed(sens["dsads"]["reset_grid_pp"]["0"], 3)} п.п. Преимущество именно предложенного кодировщика и приёмника не установлено ни на одном наборе.

## Дизайн и критерии

[DSADS](DSADS.md) и [MHEALTH](MHEALTH.md) дают реальные синхронные ускорения. Анонимность смоделирована. Каждый прибор посылает два бита, всего шесть без служебных данных. Приёмник видит запрос и гистограмму 64 других случайно выбранных пакетов того же человека без меток. Слоты сохраняют одну из шести равновероятных перестановок. Если расположения известны, задача меняется.

Сначала фиксируются люди, история и запросы. Внутри направления люди равновероятны, у каждого равновероятны его запросы. Итог усредняет два направления поровну. Для этой конечной смеси доли правильных ответов и ошибок вычислены полным перебором. Они не дают доверительных интервалов для новых людей и новых историй. Перестановки и окна одного участника зависимы.

**Δ означает точность `roster` минус точность сравнения в п.п.** Для семейства взята наименьшая Δ. Первые две строки составляют основной критерий, следующие две усиливают требования к доступной информации, последние две проверяют отдельные компоненты. Пороги проверены по дробям до округления.

{gates(data)}

## Оба направления разбиения

В направлении 0 обучение идёт на первой половине участников по ID, в направлении 1 — на второй. В таблице приведены точности в процентах и разности в п.п. Колонка «Байты» показывает размер кодировщика и приёмника при сериализации pickle 5. Последняя колонка даёт время их совместного обучения в секундах и медиану времени вызова приёмника в микросекундах. Для каждого человека усреднены 50 вызовов на **всей группе его запросов** с одной историей. Извлечение признаков и кодирование в этот вызов не входят.

{directions(data, timing)}

Знак меняется, если Δ в двух направлениях строго противоположны. Ничья к сменам знака не относится. Счётчики относятся к строкам следующей таблицы, включая связанные между собой сравнения.

{instability(data, "dsads")}
{instability(data, "mhealth")}

## Контроли и неудачные варианты

На DSADS `aligned`, кодировка с обучающей целью при известных позициях, дала 45,41% против 43,75% у `roster`. Жёсткое сопоставление `hard` с кодировкой `roster` дало 43,77%. На MHEALTH кодировка `unordered`, обученная без истории, с последующим приёмником с историей дала 74,50%, а факторизованный приёмник `factor` с исходным кодом — 74,52% против 71,69%. Сочетание двух замен в этих числах не проверялось.

{comparisons(data)}

- `single` делает прогноз без истории. `known` получает правильную привязку. Совпадение его точности с `hard` само по себе не доказывает правильность восстановления всех соответствий. `likelihood`, `site` и `pooled` используют правдоподобие, маргинальные частоты или объединённый профиль. `forest` использует ExtraTrees.
- В строках `aligned` … `invariant` меняется кодировщик. После каждого обучается тот же тип приёмника. [Определения контролей](controls.py) и [простые кодировки](packets.py) фиксированы до проверки.
- [Точные пределы](THEORY.md) используют закон тестовой смеси, включая метки, для подсчёта достижимой точности. `oracle_single` видит один пакет, `oracle_codes` берёт максимум такого предела по двенадцати кодам отдельно в каждом направлении. `oracle_user` дополнительно знает ID человека, `oracle_named_user` также знает привязку. `oracle_history` знает гистограмму истории и пакет. Равенство двух последних на этих данных не гарантировано на новой выборке.
- `history4` и `history16` укорачивают историю при неизменных запросах. `chronological` берёт первые 64 окна архива, меняя и историю, и запросы. Сравнение с пределом на исходных запросах для этого варианта неприменимо. `map_reset_oracle` — предел с ID человека при независимо выбранной привязке запроса.

## Насколько важна постоянная привязка

Пусть с вероятностью `r` для запроса заново выбирается равномерная перестановка, иначе сохраняется прежняя. При повторном выборе совпадение возможно с вероятностью 1/6. `map_reset` соответствует `r = 1` и полному перебору 36 пар. Для фиксированного правила выигрыш над `oracle_single` равен `G(r) = g − rL`, где `g` — исходный выигрыш, `L` — потеря точности от полного переназначения. Распределение одного пакета и его класса сохраняется, поэтому предел по одному пакету остаётся тем же. Таблица показывает G(r) в п.п.

{grid}

На MHEALTH условие G(r) > 0 выполняется при **r < {fmt(100*zero)}%** с округлением порога. Это соответствует вероятности фактической смены привязки {fmt(100*zero*5/6)}%. Для G(r) > 0,5 п.п. порог ниже, r < {fmt(100*half)}%. На DSADS уже при r = 0 положительного выигрыша нет.

Отдельно рассмотрим отклонение совместного закона наблюдений и классов от заданной смеси на расстояние полной вариации не более ε. При неизменных коде и доступе к данным точность фиксированного правила и оптимум по одному пакету изменяются каждый не более чем на ε. Нижняя граница выигрыша в долях равна `g − rL − 2ε`. При r = 10% и ε = 0,01 она равна {signed(sens["dsads"]["lower_example_pp"], 3)} п.п. для DSADS и {signed(m["lower_example_pp"], 3)} п.п. для MHEALTH. Эти параметры иллюстративны. Отрицательная граница не доказывает проигрыша.

## Воспроизведение

[CSV](summary.csv) содержит точности, ошибки и Δ по набору, направлению и человеку. Общие пределы не приписываются отдельным людям. `one_packet_limit_for_code_pct` даёт предел по одному пакету с указанной кодировкой. Размеры, настройка, обучение и время вызова относятся к `roster`. Поле `study_predict_total_s` охватывает также обучение и проверку контролей в направлении. Пропуски означают, что показатель не определён или отсутствует в источнике. Проверка `python -B -m placement_study.report --check` читает только [метрики](results/metrics.json), [замеры](results/timing.json) и [независимый пересчёт](results/exact.json). Для пересборки укажите `--write`. [Независимый код](independent.py) сверяет все 30 показателей в каждом направлении, включая сокращённые истории, архивный порядок и сброс.

В двух запусках совпали SHA-256 следующих файлов. Скрипт отчёта проверяет хеш метрик. Сумма решений зафиксирована по протоколу повтора.

- `predictions.json` — `{PREDICTIONS_SHA}`
- `metrics.json` — `{METRICS_SHA}`
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data, timing, proof = read()
    for name, text in [("RESULTS.md", render_md(data, timing, proof)),
                       ("summary.csv", render_csv(data, timing))]:
        path = BASE/name
        content = text.encode("utf-8")
        if args.write:
            path.write_bytes(content)
        elif not path.is_file() or path.read_bytes().replace(b"\r\n", b"\n") != content:
            raise SystemExit(f"Missing or obsolete {name}")
        print(name, "written" if args.write else "OK")


if __name__ == "__main__":
    main()
