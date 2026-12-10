"""Helpers shared by the blocks of research/pipeline/.

env         .env lookup and the repository root
files       JSON / JSONL read and write, file hashes, prompt files
openrouter  one OpenRouter HTTP request (callers own their retry policy)
benchmark   benchmark folder, its fingerprint and the work folder of the parsing steps
timings     append-only timings.jsonl
"""
