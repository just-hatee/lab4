import argparse
import csv
import json
import re
import sys
import wave
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

SAMPLE_RATE = 16000
CHUNK_FRAMES = 4000
PER_CLASS_PER_SPLIT = 4
DEFAULT_MODEL = "models/vosk-model-small-ru-0.22"
SPLITS = ("train", "test")
PREDICTION_FIELDS = [
    "clip_id",
    "wav_path",
    "speaker_id",
    "card_id",
    "true_category",
    "transcript_manual",
    "asr_raw",
    "manual_norm",
    "asr_norm",
    "pred_manual",
    "pred_asr",
    "changed",
]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def write_csv(path, fields, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def normalize(text):
    text = re.sub(r"[^\w\s]|_", " ", (text or "").lower())
    return " ".join(text.split())


def check_wav(path):
    if not path.is_file():
        return ["файл не найден"]
    try:
        with wave.open(str(path), "rb") as wf:
            problems = []
            if wf.getcomptype() != "NONE":
                problems.append("не PCM")
            if wf.getnchannels() != 1:
                problems.append(f"каналов {wf.getnchannels()}, нужен 1")
            if wf.getsampwidth() != 2:
                problems.append(f"ширина сэмпла {wf.getsampwidth()} байт, нужно 2")
            if wf.getframerate() != SAMPLE_RATE:
                problems.append(f"частота {wf.getframerate()} Гц, нужна {SAMPLE_RATE}")
            if wf.getnframes() == 0:
                problems.append("нет кадров")
            return problems
    except (wave.Error, EOFError) as exc:
        return [f"не читается как WAV PCM: {exc}"]


def audit(data_dir):
    errors = []

    def err(name, line, message):
        where = f"{name}, строка {line}" if line else name
        errors.append(f"{where}: {message}")

    paths = {name: data_dir / name for name in ("plan.csv", "cards.csv", "dataset.csv")}
    absent = [name for name, p in paths.items() if not p.is_file()]
    for name in absent:
        err(name, None, "файл не найден")
    if absent:
        return errors, [], []

    plan_fields, plan_rows = read_csv(paths["plan.csv"])
    _, card_rows = read_csv(paths["cards.csv"])
    data_fields, rows = read_csv(paths["dataset.csv"])

    classes = []
    for card in card_rows:
        if card["category"] not in classes:
            classes.append(card["category"])
    cards = {c["card_id"]: c for c in card_rows}
    plan = {p["clip_id"]: p for p in plan_rows}

    if data_fields != plan_fields:
        err("dataset.csv", 1, f"заголовок {data_fields} не совпадает с plan.csv {plan_fields}")
    if len(rows) != len(plan_rows):
        err("dataset.csv", None, f"строк {len(rows)}, в plan.csv {len(plan_rows)}")

    seen_clips = {}
    seen_wavs = {}
    for i, row in enumerate(rows, start=2):
        clip = row.get("clip_id", "")
        wav_rel = row.get("wav_path", "")
        if clip in seen_clips:
            err("dataset.csv", i, f"clip_id {clip} повторяется (первая строка {seen_clips[clip]})")
        seen_clips.setdefault(clip, i)
        if wav_rel in seen_wavs:
            err("dataset.csv", i, f"wav_path {wav_rel} повторяется (первая строка {seen_wavs[wav_rel]})")
        seen_wavs.setdefault(wav_rel, i)

        expected = plan.get(clip)
        if expected is None:
            err("dataset.csv", i, f"clip_id {clip} нет в plan.csv")
        else:
            for field in ("wav_path", "card_id", "category", "split"):
                if row.get(field) != expected[field]:
                    err("dataset.csv", i, f"{field}={row.get(field)!r}, в plan.csv {expected[field]!r}")

        card = cards.get(row.get("card_id", ""))
        if card is None:
            err("dataset.csv", i, f"card_id {row.get('card_id')!r} нет в cards.csv")
        else:
            if row.get("category") != card["category"]:
                err("dataset.csv", i, f"category={row.get('category')!r}, в cards.csv {card['category']!r}")
            if row.get("split") != card["split"]:
                err("dataset.csv", i, f"split={row.get('split')!r}, в cards.csv {card['split']!r}")

        if row.get("split") not in SPLITS:
            err("dataset.csv", i, f"split={row.get('split')!r}, допустимо train или test")
        if row.get("category") not in classes:
            err("dataset.csv", i, f"category={row.get('category')!r} вне классов {classes}")
        if not (row.get("speaker_id") or "").strip():
            err("dataset.csv", i, "speaker_id не заполнен")

        transcript = (row.get("transcript_manual") or "").strip()
        if not transcript:
            err("dataset.csv", i, "transcript_manual не заполнен")
        elif not normalize(transcript):
            err("dataset.csv", i, "transcript_manual не содержит слов")
        elif re.search(r"\d", transcript):
            err("dataset.csv", i, "в transcript_manual цифры, числа нужно писать словами")

        for problem in check_wav(data_dir / wav_rel):
            err("dataset.csv", i, f"{wav_rel}: {problem}")

    for clip in plan:
        if clip not in seen_clips:
            err("dataset.csv", None, f"нет строки для clip_id {clip} из plan.csv")

    counts = Counter((r.get("category"), r.get("split")) for r in rows)
    for category in classes:
        for split in SPLITS:
            n = counts[(category, split)]
            if n != PER_CLASS_PER_SPLIT:
                err("dataset.csv", None, f"класс {category}, {split}: {n} записей, нужно {PER_CLASS_PER_SPLIT}")

    splits_by_card = {}
    for i, row in enumerate(rows, start=2):
        splits_by_card.setdefault(row.get("card_id"), set()).add(row.get("split"))
    for card_id, splits in splits_by_card.items():
        if len(splits) > 1:
            err("dataset.csv", None, f"карточка {card_id} встречается и в train, и в test")

    return errors, rows, classes


def load_model(model_dir):
    from vosk import Model, SetLogLevel

    SetLogLevel(-1)
    return Model(str(model_dir))


def transcribe(model, path):
    from vosk import KaldiRecognizer

    recognizer = KaldiRecognizer(model, SAMPLE_RATE)
    parts = []
    with wave.open(str(path), "rb") as wf:
        while True:
            chunk = wf.readframes(CHUNK_FRAMES)
            if not chunk:
                break
            if recognizer.AcceptWaveform(chunk):
                parts.append(json.loads(recognizer.Result()).get("text", ""))
    parts.append(json.loads(recognizer.FinalResult()).get("text", ""))
    return " ".join(p for p in parts if p)


def pct(x):
    return f"{x:.4f}"


def matrix_lines(classes, matrix):
    width = max(len(c) for c in classes + ["true \\ pred"]) + 2
    lines = ["true \\ pred".ljust(width) + "".join(c.rjust(width) for c in classes)]
    for name, values in zip(classes, matrix):
        lines.append(name.ljust(width) + "".join(str(v).rjust(width) for v in values))
    return lines


def describe_case(item):
    true = item["true_category"]
    ok_m = item["pred_manual"] == true
    ok_a = item["pred_asr"] == true
    if not ok_m and not ok_a and item["pred_manual"] == item["pred_asr"]:
        return "ошибка в обоих прогонах, класс не изменился"
    if not ok_m and not ok_a:
        return "ошибка в обоих прогонах, класс изменился"
    if ok_m and not ok_a:
        return "верно по ручному тексту, ошибка после распознавания"
    if not ok_m and ok_a:
        return "ошибка по ручному тексту, верно после распознавания"
    return "верно в обоих прогонах, класс сохранился"


def build_report(ctx):
    classes = ctx["classes"]
    rows = ctx["rows"]
    items = ctx["items"]
    lines = []
    add = lines.append

    add("ЛАБОРАТОРНАЯ РАБОТА № 4. ГОЛОСОВАЯ ДИСПЕТЧЕРСКАЯ")
    add("Вариант 05. Техническая поддержка офиса")
    add("")
    add("1. Окружение")
    add(f"Python {sys.version.split()[0]}")
    add(f"vosk {version('vosk')}")
    add(f"scikit-learn {version('scikit-learn')}")
    add(f"Модель Vosk: {ctx['model_name']}")
    add("Классификатор: TfidfVectorizer() + LogisticRegression(max_iter=1000, random_state=0)")
    add("")

    add("2. Датасет")
    speakers = sorted({r["speaker_id"].strip() for r in rows})
    add(f"Всего записей: {len(rows)}, дикторов: {len(speakers)} ({', '.join(speakers)})")
    counts = Counter((r["category"], r["split"]) for r in rows)
    add("Записей по категориям:")
    add("  категория   train   test")
    for c in classes:
        add(f"  {c.ljust(10)}  {str(counts[(c, 'train')]).rjust(5)}  {str(counts[(c, 'test')]).rjust(5)}")
    add("Аудит структуры, дикторов, баланса классов, WAV и разбиения пройден без ошибок.")
    add("")

    add("3. Распознавание Vosk")
    add(f"Распознано тестовых WAV: {len(items)}")
    add(f"Записей с пустым результатом распознавания: {ctx['empty_asr']}")
    add("")

    add("4. Результаты")
    add(f"macro-F1, ручной текст: {pct(ctx['f1_manual'])}")
    add(f"macro-F1, текст Vosk:   {pct(ctx['f1_asr'])}")
    add(f"Разность (Vosk минус ручной): {ctx['f1_asr'] - ctx['f1_manual']:+.4f}")
    add(f"Точность (accuracy), ручной текст: {pct(ctx['acc_manual'])}")
    add(f"Точность (accuracy), текст Vosk:   {pct(ctx['acc_asr'])}")
    add(f"Записей, у которых предсказание изменилось: {ctx['changed']} из {len(items)}")
    add("")
    add("Матрица ошибок, ручной текст (строки: истина, столбцы: предсказание):")
    lines.extend(matrix_lines(classes, ctx["cm_manual"]))
    add("")
    add("Матрица ошибок, текст Vosk (строки: истина, столбцы: предсказание):")
    lines.extend(matrix_lines(classes, ctx["cm_asr"]))
    add("")

    add("5. Разбор трёх записей")
    for n, item in enumerate(ctx["examples"], start=1):
        add(f"Запись {n}: {item['clip_id']} (диктор {item['speaker_id']})")
        add(f"  Истинная категория: {item['true_category']}")
        add(f"  Ручная расшифровка: {item['transcript_manual']}")
        add(f"  Расшифровка Vosk: {item['asr_raw'] if item['asr_raw'] else '(пусто)'}")
        add(f"  Предсказание по ручному тексту: {item['pred_manual']}")
        add(f"  Предсказание по тексту Vosk: {item['pred_asr']}")
        add(f"  Итог: {describe_case(item)}")
    add("")

    add("6. Ошибки и выводы")
    wrong_m = [i for i in items if i["pred_manual"] != i["true_category"]]
    wrong_a = [i for i in items if i["pred_asr"] != i["true_category"]]
    new_errors = [i for i in wrong_a if i["pred_manual"] == i["true_category"]]
    fixed = [i for i in wrong_m if i["pred_asr"] == i["true_category"]]
    add(f"Ошибки на ручном тексте: {len(wrong_m)}")
    for i in wrong_m:
        add(f"  {i['clip_id']}: истина {i['true_category']}, предсказано {i['pred_manual']}; текст: {i['manual_norm']}")
    add(f"Ошибки на тексте Vosk: {len(wrong_a)}")
    for i in wrong_a:
        add(f"  {i['clip_id']}: истина {i['true_category']}, предсказано {i['pred_asr']}; текст: {i['asr_norm'] or '(пусто)'}")
    add(f"Новые ошибки после распознавания: {len(new_errors)}")
    for i in new_errors:
        add(f"  {i['clip_id']}: ручной «{i['manual_norm']}» -> Vosk «{i['asr_norm'] or '(пусто)'}»")
    add(f"Ошибки ручного текста, исправленные после распознавания: {len(fixed)}")
    for i in fixed:
        add(f"  {i['clip_id']}: ручной «{i['manual_norm']}» -> Vosk «{i['asr_norm'] or '(пусто)'}»")
    add("")
    add(f"Дикторы train: {', '.join(sorted(ctx['train_speakers']))}")
    add(f"Дикторы test: {', '.join(sorted(ctx['test_speakers']))}")
    if ctx["unseen_speakers"]:
        add(f"Голоса test, не встречавшиеся в train: {', '.join(sorted(ctx['unseen_speakers']))}")
        add("Часть тестовых голосов в обучении не участвовала, поэтому эксперимент частично отражает работу на новых голосах.")
    else:
        add("Все голоса из test встречались при обучении, по этому эксперименту нельзя судить о качестве на новых голосах.")
    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser(description="ЛР4, вариант 05: голосовая диспетчерская")
    parser.add_argument("--data-dir", default=".", help="папка с dataset.csv, plan.csv, cards.csv и audio/")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="путь к модели Vosk")
    parser.add_argument("--out-dir", default=None, help="куда писать результаты, по умолчанию data-dir")
    parser.add_argument("--audit-only", action="store_true", help="только проверить датасет")
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    errors, rows, classes = audit(data_dir)
    if errors:
        print(f"Аудит не пройден, ошибок: {len(errors)}", file=sys.stderr)
        for message in errors:
            print(f" - {message}", file=sys.stderr)
        return 1
    print("Аудит пройден")
    if args.audit_only:
        return 0

    model_dir = Path(args.model).resolve()
    if not (model_dir / "am").is_dir() or not (model_dir / "conf").is_dir():
        print(f"Модель Vosk не найдена или неполная: {model_dir}", file=sys.stderr)
        return 2

    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]

    model = load_model(model_dir)
    items = []
    for n, row in enumerate(test_rows, start=1):
        asr_raw = transcribe(model, data_dir / row["wav_path"])
        print(f"[{n}/{len(test_rows)}] {row['clip_id']}: {asr_raw or '(пусто)'}")
        items.append(
            {
                "clip_id": row["clip_id"],
                "wav_path": row["wav_path"],
                "speaker_id": row["speaker_id"].strip(),
                "card_id": row["card_id"],
                "true_category": row["category"],
                "transcript_manual": row["transcript_manual"].strip(),
                "asr_raw": asr_raw,
                "manual_norm": normalize(row["transcript_manual"]),
                "asr_norm": normalize(asr_raw),
            }
        )

    vectorizer = TfidfVectorizer()
    x_train = vectorizer.fit_transform([normalize(r["transcript_manual"]) for r in train_rows])
    y_train = [r["category"] for r in train_rows]
    classifier = LogisticRegression(max_iter=1000, random_state=0)
    classifier.fit(x_train, y_train)

    y_true = [i["true_category"] for i in items]
    pred_manual = list(classifier.predict(vectorizer.transform([i["manual_norm"] for i in items])))
    pred_asr = list(classifier.predict(vectorizer.transform([i["asr_norm"] for i in items])))
    for item, pm, pa in zip(items, pred_manual, pred_asr):
        item["pred_manual"] = str(pm)
        item["pred_asr"] = str(pa)
        item["changed"] = int(pm != pa)

    f1_manual = f1_score(y_true, pred_manual, labels=classes, average="macro", zero_division=0)
    f1_asr = f1_score(y_true, pred_asr, labels=classes, average="macro", zero_division=0)
    cm_manual = confusion_matrix(y_true, pred_manual, labels=classes)
    cm_asr = confusion_matrix(y_true, pred_asr, labels=classes)

    def rank(item):
        changed = item["pred_manual"] != item["pred_asr"]
        wrong = item["pred_manual"] != item["true_category"] or item["pred_asr"] != item["true_category"]
        return (not changed, not wrong)

    examples = sorted(items, key=rank)[:3]
    train_speakers = {r["speaker_id"].strip() for r in train_rows}
    test_speakers = {r["speaker_id"].strip() for r in test_rows}

    ctx = {
        "rows": rows,
        "classes": classes,
        "items": items,
        "model_name": model_dir.name,
        "empty_asr": sum(1 for i in items if not i["asr_norm"]),
        "f1_manual": f1_manual,
        "f1_asr": f1_asr,
        "acc_manual": sum(a == b for a, b in zip(y_true, pred_manual)) / len(items),
        "acc_asr": sum(a == b for a, b in zip(y_true, pred_asr)) / len(items),
        "changed": sum(i["changed"] for i in items),
        "cm_manual": cm_manual,
        "cm_asr": cm_asr,
        "examples": examples,
        "train_speakers": train_speakers,
        "test_speakers": test_speakers,
        "unseen_speakers": test_speakers - train_speakers,
    }

    write_csv(
        out_dir / "predictions.csv",
        PREDICTION_FIELDS,
        [[i[f] for f in PREDICTION_FIELDS] for i in items],
    )
    header = ["true_category"] + classes
    write_csv(out_dir / "confusion_manual.csv", header, [[c] + list(map(int, r)) for c, r in zip(classes, cm_manual)])
    write_csv(out_dir / "confusion_asr.csv", header, [[c] + list(map(int, r)) for c, r in zip(classes, cm_asr)])
    (out_dir / "report.txt").write_text(build_report(ctx), encoding="utf-8")

    print(f"macro-F1 ручной: {pct(f1_manual)}, Vosk: {pct(f1_asr)}, смен класса: {ctx['changed']}")
    print(f"Результаты записаны в {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
