"""Offline scoring of the butterfly annotation exam and hidden controls."""
import json
from itertools import permutations
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
MIN_IOU = 0.5
PASS_SCORE = 12


def iou(a, b):
    """Intersection over union for normalized (left, top, right, bottom)."""
    left, top, right, bottom = a
    x1, y1, x2, y2 = b
    intersection = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
    union = (right - left) * (bottom - top) + (x2 - x1) * (y2 - y1) - intersection
    return intersection / union if union > 0 else 0


def corners(box):
    left, top = box["left"], box["top"]
    return left, top, left + box["width"], top + box["height"]


def correct(answer, reference):
    expected_status = "boxed" if reference else "empty"
    boxes = [corners(box) for box in answer["boxes"]]
    if answer["status"] != expected_status or len(boxes) != len(reference):
        return False
    # Each reference photo has at most two objects, so try every pairing.
    return any(all(iou(box, target) >= MIN_IOU for box, target in zip(order, reference))
               for order in permutations(boxes))


def score(answers, reference):
    if answers.keys() != reference.keys():
        raise ValueError("Идентификаторы фото в ответах и эталоне не совпадают")
    return sum(correct(answers[photo_id], boxes) for photo_id, boxes in reference.items())


def main():
    reference = json.loads((DATA / "reference.json").read_text())
    answers = json.loads((DATA / "answers.json").read_text())
    passed = 0
    for number, attempt in enumerate(answers["exam"], start=1):
        points = score(attempt, reference["exam"])
        passed += points >= PASS_SCORE
        decision = "допуск" if points >= PASS_SCORE else "ниже порога"
        print(f"Экзамен {number}: {points}/{len(reference['exam'])} — {decision}")
    print(f"Прошли экзамен: {passed}/{len(answers['exam'])}")
    points = score(answers["controls"], reference["controls"])
    print(f"Скрытые проверки: {points}/{len(reference['controls'])}")


if __name__ == "__main__":
    main()
