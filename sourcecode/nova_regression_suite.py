import sqlite3
from pathlib import Path
from nova_main import NovaMainSystem, DB_PATH


def run_regression_gate():
    # Clean polluted Chrome 150 row from earlier test
    with sqlite3.connect(DB_PATH) as conn:
        web_cols = {r[1] for r in conn.execute("PRAGMA table_info(web_knowledge_cache)").fetchall()}
        if "original_query" in web_cols:
            conn.execute("DELETE FROM web_knowledge_cache WHERE original_query LIKE '%which one starts faster%' OR norm_query LIKE '%which one starts faster%'")
        elif "query" in web_cols:
            conn.execute("DELETE FROM web_knowledge_cache WHERE query LIKE '%which one starts faster%'")
        conn.execute("DELETE FROM verified_dsl_replay WHERE prompt LIKE '%Three positive accounts X, Y, and Z%'")
        conn.commit()

    sys_nova = NovaMainSystem()
    results = []

    print("\n" + "=" * 94)
    print("🛡️  NOVA-3 AUTOMATED REGRESSION SUITE (ENSURING OLD PROBLEMS STAY FIXED!)")
    print("=" * 94)

    # 1. Multi-Fact State Synthesis (Must recall BOTH 'NVIDIA' and 'Elden Ring' without cutting off!)
    print("\n[TEST 1] Multi-Fact SQLite Recall ('NVIDIA' + 'Elden Ring')...")
    ans1 = sys_nova.run_query("who created you and what is Abhiram's dream company and favorite game?")
    ok1 = isinstance(ans1, str) and "nvidia" in ans1.lower() and "elden ring" in ans1.lower()
    results.append(("Multi-Fact State LoRA ('NVIDIA' + 'Elden Ring')", ok1))

    # 2. Scope Separation: Local Laptop RAM vs External Game RAM ('GTA 6 on PC')
    print("\n[TEST 2] Vector Router Scope Check ('GTA 6 RAM on PC' vs 'My Laptop RAM')...")
    intent_gta, _ = sys_nova.classify_intent_hybrid("how much RAM does GTA 6 need on PC?")
    intent_lap, _ = sys_nova.classify_intent_hybrid("yo is my machine running out of free RAM or disk space right now?")
    ok2 = (intent_gta == "WEB_KNOWLEDGE") and (intent_lap == "SENSORIUM_STATUS")
    results.append(("Vector Router Scope ('GTA 6' -> Web vs 'My Machine' -> Sensorium)", ok2))

    # 3. Context-Linked Follow-Up Search (Docker vs VMs -> 'which one starts faster and uses less RAM?')
    print("\n[TEST 3] Context-Linked Follow-Up Search (Docker vs VMs -> 'which one starts faster?')...")
    sys_nova.run_query("what is the difference between Docker containers and virtual machines?")
    ans3 = sys_nova.run_query("which one starts faster and uses less RAM?")
    ok3 = isinstance(ans3, str) and ("container" in ans3.lower() or "docker" in ans3.lower() or "virtual" in ans3.lower()) and "chrome" not in ans3.lower()
    results.append(("Context-Linked Follow-Up ('which one' -> Docker/VMs, NOT Chrome)", ok3))

    # 4. Z3 3-Variable 'X, Y, Z' Grand-Total Integrity ('X + Y + Z == 240' -> {'X': 40, 'Y': 80, 'Z': 120})
    print("\n[TEST 4] Z3 3-Variable 'X, Y, Z' Grand-Total Sum Integrity...")
    res4 = sys_nova.run_query(
        "Three positive accounts X, Y, and Z (X > 0, Y > 0, Z > 0) hold 240 dollars altogether. "
        "Y holds twice as much as X, and Z holds 40 more dollars than Y. Find X, Y, and Z."
    )
    ok4 = isinstance(res4, dict) and res4.get("solution") == {"X": 40, "Y": 80, "Z": 120}
    results.append(("Z3 3-Var Sum Integrity ({'X': 40, 'Y': 80, 'Z': 120}, sum == 240)", ok4))

    # 5. Old Z3 OOD Fraction Problem ('P, Q, R == 108' -> {'P': 54, 'Q': 18, 'R': 36})
    print("\n[TEST 5] Old Z3 Fraction Problem Regression Check ('P, Q, R == 108')...")
    res5 = sys_nova.run_query(
        "Across three positive clusters P, Q, and R (P > 0, Q > 0, R > 0), Q handles one-third as many requests as P, "
        "while Q handles 18 fewer requests than R. Altogether they handle 108 requests. Determine P, Q, and R."
    )
    ok5 = isinstance(res5, dict) and res5.get("solution") == {"P": 54, "Q": 18, "R": 36}
    results.append(("Z3 Fraction Regression ({'P': 54, 'Q': 18, 'R': 36})", ok5))

    print("\n" + "=" * 94)
    print("📊 PERMANENT REGRESSION SCORECARD")
    print("=" * 94)
    passed = sum(1 for _, ok in results if ok)
    for name, ok in results:
        print(f"  {'✅ PASS' if ok else '❌ FAIL'} | {name}")
    print("-" * 94)
    print(f"🏆 Total Regression Score: {passed}/{len(results)} ({100.0 * passed / len(results):.1f}%)")
    print("=" * 94)


if __name__ == "__main__":
    run_regression_gate()
