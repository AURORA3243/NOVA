from dataclasses import dataclass
from typing import List


@dataclass
class LabeledQuery:
    query: str
    gold: str  # SENSORIUM, Z3_MATH, WEB_SEARCH, CODE_GEN, FALLBACK_CHAT


# 50 DEV queries (includes 14 FALLBACK_CHAT / near-miss / ambiguous queries)
DEV_50: List[LabeledQuery] = [
    # SENSORIUM (8)
    LabeledQuery("how much free memory is left on my laptop", "SENSORIUM"),
    LabeledQuery("what is my current cpu load average", "SENSORIUM"),
    LabeledQuery("check available ram right now", "SENSORIUM"),
    LabeledQuery("show system memory and load status", "SENSORIUM"),
    LabeledQuery("is ram getting full on this machine", "SENSORIUM"),
    LabeledQuery("read current memory usage from proc", "SENSORIUM"),
    LabeledQuery("how much swap and ram are free", "SENSORIUM"),
    LabeledQuery("give me a quick hardware load check", "SENSORIUM"),

    # Z3_MATH (8)
    LabeledQuery("two pipes fill a tank in total capacity 36 and one is double the other", "Z3_MATH"),
    LabeledQuery("find integers x and y such that x plus y equals 24 and x is 5 more than y", "Z3_MATH"),
    LabeledQuery("solve for integer variables a and b where a is three times b and their sum is 60", "Z3_MATH"),
    LabeledQuery("two boxes weigh 45 kg together and the heavier one is twice the lighter", "Z3_MATH"),
    LabeledQuery("find positive integers n and m with sum 19 and difference 3", "Z3_MATH"),
    LabeledQuery("determine integer values for x and y satisfying x + 2y = 20 and y = 4", "Z3_MATH"),
    LabeledQuery("two tasks take 50 minutes total and one takes four times as long as the other", "Z3_MATH"),
    LabeledQuery("find integers u and v where u is twice v and u + v = 27", "Z3_MATH"),

    # WEB_SEARCH (10)
    LabeledQuery("who won the nobel prize in chemistry in 2024", "WEB_SEARCH"),
    LabeledQuery("when was the rust programming language first released", "WEB_SEARCH"),
    LabeledQuery("who invented the quicksort algorithm", "WEB_SEARCH"),
    LabeledQuery("what year did linux 1.0 come out", "WEB_SEARCH"),
    LabeledQuery("who wrote the book the c programming language", "WEB_SEARCH"),
    LabeledQuery("what is the difference between tls 1.2 and tls 1.3", "WEB_SEARCH"),
    LabeledQuery("how does btrfs copy on write work", "WEB_SEARCH"),
    LabeledQuery("when was sqlite first released", "WEB_SEARCH"),
    LabeledQuery("who created git and in what year", "WEB_SEARCH"),
    LabeledQuery("what is the difference between mutex and semaphore", "WEB_SEARCH"),

    # CODE_GEN (10)
    LabeledQuery("write a python function to flatten a nested list", "CODE_GEN"),
    LabeledQuery("write a bash one-liner to find large files in a directory", "CODE_GEN"),
    LabeledQuery("write a python function to deduplicate a list preserving order", "CODE_GEN"),
    LabeledQuery("write a sql query to count rows grouped by status", "CODE_GEN"),
    LabeledQuery("write a python function to retry a call with backoff", "CODE_GEN"),
    LabeledQuery("write a small python script to parse csv lines", "CODE_GEN"),
    LabeledQuery("write a python function to compute fibonacci numbers", "CODE_GEN"),
    LabeledQuery("write a python decorator that times function execution", "CODE_GEN"),
    LabeledQuery("write a python function to validate an ipv4 address string", "CODE_GEN"),
    LabeledQuery("write a small python helper to chunk a list into batches", "CODE_GEN"),

    # FALLBACK_CHAT: near-misses + short ambiguous queries (14)
    LabeledQuery("explain how a hash table works", "FALLBACK_CHAT"),
    LabeledQuery("what does big o notation mean conceptually", "FALLBACK_CHAT"),
    LabeledQuery("run it", "FALLBACK_CHAT"),
    LabeledQuery("do that again", "FALLBACK_CHAT"),
    LabeledQuery("why did that happen earlier", "FALLBACK_CHAT"),
    LabeledQuery("tell me a short joke", "FALLBACK_CHAT"),
    LabeledQuery("what is a good habit for staying focused", "FALLBACK_CHAT"),
    LabeledQuery("make it shorter", "FALLBACK_CHAT"),
    LabeledQuery("explain binary search trees in plain words", "FALLBACK_CHAT"),
    LabeledQuery("how should i structure my study notes", "FALLBACK_CHAT"),
    LabeledQuery("try the other way", "FALLBACK_CHAT"),
    LabeledQuery("what do you think about that", "FALLBACK_CHAT"),
    LabeledQuery("explain race conditions in simple terms", "FALLBACK_CHAT"),
    LabeledQuery("hold on wait a second", "FALLBACK_CHAT"),
]

# 50 UNTOUCHED TEST queries (includes 14 FALLBACK_CHAT / near-miss / ambiguous queries)
TEST_50: List[LabeledQuery] = [
    # SENSORIUM (8)
    LabeledQuery("check how much free ram is available right now", "SENSORIUM"),
    LabeledQuery("what is the system cpu load right now", "SENSORIUM"),
    LabeledQuery("show current memory availability on my pc", "SENSORIUM"),
    LabeledQuery("check free ram and processor load", "SENSORIUM"),
    LabeledQuery("how much system memory is unused right now", "SENSORIUM"),
    LabeledQuery("read current load average and free ram", "SENSORIUM"),
    LabeledQuery("is my ram usage high right now", "SENSORIUM"),
    LabeledQuery("check available ram on this linux box", "SENSORIUM"),

    # Z3_MATH (8)
    LabeledQuery("two cables have total length 42 and one is five times the other", "Z3_MATH"),
    LabeledQuery("find integers x and y where x plus y equals 33 and x is twice y", "Z3_MATH"),
    LabeledQuery("solve for integer values a and b with sum 28 and difference 6", "Z3_MATH"),
    LabeledQuery("two workers pack 65 items together and one packs four times as many", "Z3_MATH"),
    LabeledQuery("find positive integers m and n where m is three times n and m + n = 40", "Z3_MATH"),
    LabeledQuery("determine integers x and y such that x - y = 9 and x + y = 21", "Z3_MATH"),
    LabeledQuery("two batteries have combined capacity 54 and one has twice the other", "Z3_MATH"),
    LabeledQuery("find integers p and q where p + q = 18 and p is twice q", "Z3_MATH"),

    # WEB_SEARCH (10)
    LabeledQuery("who won the turing award in 2020", "WEB_SEARCH"),
    LabeledQuery("when was python 3.0 released", "WEB_SEARCH"),
    LabeledQuery("who designed the awk programming language", "WEB_SEARCH"),
    LabeledQuery("what year was systemd first introduced", "WEB_SEARCH"),
    LabeledQuery("who wrote the original grep utility", "WEB_SEARCH"),
    LabeledQuery("what is the difference between http 2 and http 3", "WEB_SEARCH"),
    LabeledQuery("how does ext4 journaling work", "WEB_SEARCH"),
    LabeledQuery("when was docker first released", "WEB_SEARCH"),
    LabeledQuery("who created lua and in what year", "WEB_SEARCH"),
    LabeledQuery("what is the difference between tcp and udp sockets", "WEB_SEARCH"),

    # CODE_GEN (10)
    LabeledQuery("write a python function to reverse words in a sentence", "CODE_GEN"),
    LabeledQuery("write a shell command to count lines in log files", "CODE_GEN"),
    LabeledQuery("write a python function to find missing numbers in a sequence", "CODE_GEN"),
    LabeledQuery("write a sql query to select top 5 users by score", "CODE_GEN"),
    LabeledQuery("write a python function to memoize results in a dict", "CODE_GEN"),
    LabeledQuery("write a small python script to rename files safely", "CODE_GEN"),
    LabeledQuery("write a python function to check if a string is a palindrome", "CODE_GEN"),
    LabeledQuery("write a python context manager to measure elapsed time", "CODE_GEN"),
    LabeledQuery("write a python function to parse key value pairs from text", "CODE_GEN"),
    LabeledQuery("write a small python helper to read json from disk", "CODE_GEN"),

    # FALLBACK_CHAT: near-misses + short ambiguous queries (14)
    LabeledQuery("explain how a bloom filter works conceptually", "FALLBACK_CHAT"),
    LabeledQuery("what does amortized time mean in plain words", "FALLBACK_CHAT"),
    LabeledQuery("execute that command", "FALLBACK_CHAT"),
    LabeledQuery("repeat the previous step", "FALLBACK_CHAT"),
    LabeledQuery("why did that fail earlier", "FALLBACK_CHAT"),
    LabeledQuery("tell me a short story", "FALLBACK_CHAT"),
    LabeledQuery("how can i beat afternoon sluggishness", "FALLBACK_CHAT"),
    LabeledQuery("make it more concise", "FALLBACK_CHAT"),
    LabeledQuery("explain deadlock in plain words", "FALLBACK_CHAT"),
    LabeledQuery("how should i organize a weekend project", "FALLBACK_CHAT"),
    LabeledQuery("try another phrasing", "FALLBACK_CHAT"),
    LabeledQuery("what do you make of that", "FALLBACK_CHAT"),
    LabeledQuery("explain eventual consistency intuitively", "FALLBACK_CHAT"),
    LabeledQuery("wait let me rephrase", "FALLBACK_CHAT"),
]

assert len(DEV_50) == 50 and len(TEST_50) == 50
assert sum(1 for x in DEV_50 if x.gold == "FALLBACK_CHAT") == 14
assert sum(1 for x in TEST_50 if x.gold == "FALLBACK_CHAT") == 14
