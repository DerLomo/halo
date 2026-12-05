"""Decode the Halo completion-only collator labels for the exact smoke export."""
import argparse
import json
from pathlib import Path

from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from transformers import AutoTokenizer

from prepare_halo import ASSISTANT_MARKER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    collate = DataCollatorForCompletionOnlyLM(ASSISTANT_MARKER, tokenizer=tokenizer,
                                              train_on_last_assistant_only=True)
    report = {}
    for split in ("train", "validation"):
        report[split] = []
        for line in (args.export / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            messages = row["prompt"]
            encoding = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                                      return_dict=True)
            labels = collate([{"input_ids": encoding["input_ids"]}])["labels"][0]
            kept = labels[labels != -100].tolist()
            answer = tokenizer.decode(kept, skip_special_tokens=True).strip()
            marker = tokenizer.encode(ASSISTANT_MARKER, add_special_tokens=False)
            ids = encoding["input_ids"]
            start = max(i for i in range(len(ids)) if ids[i:i + len(marker)] == marker)
            expected = messages[-1]["content"].strip()
            if (messages[-1]["role"] != "assistant" or (labels[:start] != -100).any()
                    or answer not in (expected, "assistant\n" + expected)):
                raise RuntimeError(f"Incorrect target in {split}, case {row['case_id']}: {answer!r}")
            report[split].append({"case": row["case_id"], "supervised_tokens": len(kept), "target": answer})
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("Verified supervised targets", {k: len(v) for k,v in report.items()})


if __name__ == "__main__":
    main()
