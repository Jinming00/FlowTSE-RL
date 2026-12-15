"""Fixed SFT DEV cohort, with integer edits recovered from the production CSV."""
import json
from pathlib import Path


def hard_dev_report(rows, reference_path):
    reference = json.loads(Path(reference_path).read_text())
    eligible = {r['filename']:r for r in rows if r['wer_eligible']=='True'}
    if reference.keys() != eligible.keys():
        raise ValueError('DEV reference IDs changed')
    total_words = total_edits = hard_total = hard_above = hard_clean = hard_edits = 0
    for name, item in reference.items():
        row = eligible[name]
        words = item['words']
        rate = float(row['wer'])
        edits = round(rate * words)
        if (row['reference_text'] != item['reference'] or words >= 1000
                or abs(edits / words - rate) > .000501):
            raise ValueError(f'Cannot uniquely recover edits for {name}')
        total_words += words
        total_edits += edits
        if item['hard']:
            hard_total += 1
            hard_edits += edits
            hard_above += 2*edits > words
            hard_clean += edits == 0
    return dict(ref_words=total_words, edits=total_edits, corpus_wer=total_edits/total_words,
                hard_total=hard_total, hard_above_half=hard_above, crossed_to_half=hard_total-hard_above,
                hard_zero_errors=hard_clean, hard_edits=hard_edits)
