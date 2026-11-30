"""Build the review snapshot and compare the original boxes with the golden set."""

import argparse
import csv
import json
from pathlib import Path

from butterfly.core import load_rows, photo_id, prepare_rows


REVIEW_FIELDS = (
    "photo_id", "photo_url", "source_state", "boxes_json", "review_status",
    "review_count", "accept_votes", "fix_votes", "manual_votes", "load_error_votes",
    "comment_audit_needed", "approved_for_golden_set",
    "reviewer_1_verdict", "reviewer_1_comment",
    "reviewer_2_verdict", "reviewer_2_comment",
    "reviewer_3_verdict", "reviewer_3_comment",
)


def box_signature(boxes):
    return sorted(
        tuple(round(box[key], 6) for key in ("left", "top", "width", "height"))
        for box in boxes
    )


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_export", type=Path)
    parser.add_argument("golden_set", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    golden = {row["photo_id"]: row["boxes"] for row in prepare_rows(args.golden_set, "gold")}
    review = [{key: row[key] for key in REVIEW_FIELDS} for row in load_rows(args.review_export)]
    reviewed_ids = {photo_id(row["photo_id"]) for row in review}
    if len(reviewed_ids) != len(review) or not golden.keys() <= reviewed_ids:
        raise ValueError("Review export must contain each golden ID exactly once")

    changes = []
    for row in review:
        pid = photo_id(row["photo_id"])
        initial = None if row["source_state"] == "load_error" else json.loads(row["boxes_json"])
        final = golden.get(pid)
        if final is None:
            action = "excluded"
        elif initial is None:
            action = "labeled_after_load_error"
        elif box_signature(initial) == box_signature(final):
            action = "preserved"
        else:
            action = "corrected"
        changes.append({
            "photo_id": pid, "action": action,
            "original_boxes": json.dumps(initial), "golden_boxes": json.dumps(final),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "review_snapshot.csv", REVIEW_FIELDS, review)
    write_csv(args.output_dir / "corrections.csv",
              ("photo_id", "action", "original_boxes", "golden_boxes"), changes)


if __name__ == "__main__":
    main()
