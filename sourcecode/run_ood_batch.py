import nova_main

OOD_CASES = [
    (
        "ood_type_1_inv",
        "Across three positive clusters P, Q, and R (P > 0, Q > 0, R > 0), Q handles one-third as many requests as P, while Q handles 22 fewer requests than R. Altogether they handle 97 requests.",
        "VARS: P, Q, R | CONSTRAINTS: P > 0; Q > 0; R > 0; P + Q + R == 97; Q == 3 * P; R == Q + 22",
    ),
    (
        "ood_type_2",
        "Two positive power banks H and K have a combined charge of 110 Wh. The difference between H and K is 16 Wh, with H larger than K.",
        "VARS: H, K | CONSTRAINTS: H > 0; K > 0; H + K == 110; H - K == 16",
    ),
    (
        "ood_type_3_distractors",
        "In rack 39 cooled by 12 fans on port 9000, two positive caches E and F store 196 MB combined. Cache E stores 3 times as much as F.",
        "VARS: E, F | CONSTRAINTS: E > 0; F > 0; E + F == 196; E == 3 * F",
    ),
    (
        "ood_type_4_pipe",
        "Two positive worker pools L and M contain 199 threads in total. Pool L has 24 more threads than 4 times Pool M.",
        "L > 0; M > 0; L + M == 199; L == 4 * M + 24",
    ),
    (
        "ood_type_6_ineq",
        "Four positive nodes W, X, Y, Z sum to 179; X uses more than twice Y; Z is positive.",
        "VARS: W, X, Y, Z | CONSTRAINTS: W > 0; X > 0; Y > 0; Z > 0; W + X + Y + Z == 179; X > 2 * Y",
    ),
    (
        "ood_type_10_ratio",
        "Two positive partitions U and V occupy 170 GB in total. Twice U equals three times V.",
        "VARS: U, V | CONSTRAINTS: U > 0; V > 0; U + V == 170; 2 * U == 3 * V",
    ),
]


def main() -> None:
    report = nova_main.evaluate_ood_dsl_batch(OOD_CASES)
    print(f"=== OOD BATCH REPORT: {report['accepted']}/{report['total']} ({report['pass_rate']*100:.1f}%) ===")
    for row in report["rows"]:
        print(
            f"- {row['id']}: clean_pass={row['clean_pass']} | status={row['status']} | "
            f"model={row['model']} | missing_nums={row['missing_nums']} | "
            f"inversion={row['inversion']} | steps={row['repair_steps']}"
        )


if __name__ == "__main__":
    main()

EXTRA_OOD_CASES = [
    (
        "ood_type_5_diff",
        "Two positive storage nodes A and B hold 150 GB combined. Node A holds 30 GB more than Node B.",
        "VARS: A, B | CONSTRAINTS: A > 0; B > 0; A + B == 150; A - B == 30",
    ),
    (
        "ood_type_7_unsat_sum",
        "Two positive replicas R1 and R2 have a combined quota of 40, while R1 alone is 55.",
        "VARS: R1, R2 | CONSTRAINTS: R1 > 0; R2 > 0; R1 + R2 == 40; R1 == 55",
    ),
]
