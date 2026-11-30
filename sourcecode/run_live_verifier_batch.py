import json
from pathlib import Path
import nova_main

LIVE_PROMPTS = [
    (
        "frac_one_third_sat",
        "Three positive queues A, B, and C have 96 jobs in total. B handles one-third as many jobs as A, and C handles 16 more jobs than B. Find A, B, and C.",
    ),
    (
        "frac_half_two_step",
        "Two positive caches X and Y hold 108 MB altogether. Y stores half as much as X. Find X and Y.",
    ),
    (
        "distractors_rack_port",
        "On rack 14 with 8 fans and port 8080, two positive workers P and Q process 125 tasks combined. P processes 4 times as many tasks as Q. Find P and Q.",
    ),
    (
        "ratio_twice_plus",
        "Two positive buffers M and N total 90 KB. M is twice N, and a third buffer K equals N plus 10 KB, making total across M, N, K equal to 100 KB. Find M, N, and K.",
    ),
    (
        "ineq_underconstrained",
        "Two positive nodes U and V handle 50 requests combined, with U handling more than V. Find U and V.",
    ),
]


def main() -> None:
    gen_fn, runner = nova_main.build_live_dsl_generator()
    log_path = Path("/home/abhiram/NOVA-3/sourcecode/nova_live_verifier_results.jsonl")
    records = []

    print("=== LIVE MODEL + Z3 VERIFIER BATCH ===")
    with log_path.open("w", encoding="utf-8") as f:
        for case_id, prompt in LIVE_PROMPTS:
            res = nova_main.generate_verified_dsl(prompt, gen_fn, max_retries=2)
            fin = res.get("result") or {}
            row = {
                "id": case_id,
                "accepted": res["accepted"],
                "attempts_used": res["attempts_used"],
                "status": fin.get("status"),
                "model": fin.get("model"),
                "missing_nums": fin.get("missing_prompt_nums"),
                "inversion_hint": fin.get("inversion_hint"),
                "unresolved_feedback": res.get("unresolved_feedback"),
                "normalized_dsl": fin.get("normalized_dsl"),
            }
            records.append(row)
            f.write(json.dumps(row) + "\n")
            print(
                f"- {case_id}: accepted={row['accepted']} | attempts={row['attempts_used']} | "
                f"status={row['status']} | model={row['model']} | "
                f"missing={row['missing_nums']} | inv={row['inversion_hint']}"
            )

    accepted = sum(1 for r in records if r["accepted"])
    print(f"\nSummary: {accepted}/{len(records)} accepted | Saved to {log_path}")


if __name__ == "__main__":
    main()
