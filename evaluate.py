import json
import os
import random
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

segment_methods = ["fixed", "sliding", "sentence"]
ranker_names = ["bm25", "minilm", "hybrid"]
hit_rules = ["lenient", "strict"]
alpha = 0.5
slack_seconds = 5

model = SentenceTransformer("all-MiniLM-L6-v2")


def squash(scores):
    low = min(scores)
    high = max(scores)
    if high == low:
        return [0.0 for score in scores]
    return [(score - low) / (high - low) for score in scores]


def to_seconds(clock_text):
    minutes, seconds = clock_text.strip().split(":")
    return int(minutes) * 60 + int(seconds)


def split_words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def read_labels():
    grouped = {}
    for raw_line in open("labels.txt", encoding="utf-8"):
        raw_line = raw_line.strip()
        if raw_line == "":
            continue
        parts = [piece.strip() for piece in raw_line.split("|")]
        range_start = to_seconds(parts[2])
        range_end = to_seconds(parts[3])
        if range_end <= range_start:
            print("check this label, end is not after start:", raw_line)
        key = (parts[0], parts[1])
        if key not in grouped:
            grouped[key] = []
        grouped[key].append((range_start, range_end))

    questions = []
    for key in grouped:
        questions.append({"query": key[0], "video_id": key[1], "ranges": grouped[key]})
    return questions


def is_hit(segment, ranges, rule_name):
    for range_start, range_end in ranges:
        if rule_name == "lenient":
            if segment["start"] < range_end and segment["end"] > range_start:
                return True
        if rule_name == "strict":
            if segment["start"] >= range_start - slack_seconds and segment["start"] <= range_end:
                return True
    return False


def drop_overlapping(ordered_segments):
    kept = []
    for segment in ordered_segments:
        clash = False
        for earlier in kept:
            if segment["start"] < earlier["end"] and segment["end"] > earlier["start"]:
                clash = True
        if not clash:
            kept.append(segment)
    return kept


def get_vectors(method_name, segments):
    cache_name = "data/vectors_" + method_name + ".npy"
    if os.path.exists(cache_name):
        return np.load(cache_name)
    texts = [segment["text"] for segment in segments]
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    np.save(cache_name, vectors)
    return vectors


def ranked_without_duplicates(scores, video_segments):
    order = sorted(range(len(video_segments)), key=lambda i: scores[i], reverse=True)
    ordered = [video_segments[i] for i in order]
    return drop_overlapping(ordered)


def first_hit_place(kept, ranges, rule_name):
    for place in range(len(kept)):
        if is_hit(kept[place], ranges, rule_name):
            return place + 1
    return None


questions = read_labels()
print("unique queries:", len(questions))

first_hits = {}
for rule_name in hit_rules:
    first_hits[rule_name] = {}
    for method_name in segment_methods:
        for ranker in ranker_names:
            first_hits[rule_name][(method_name, ranker)] = []

for method_name in segment_methods:
    segments = json.load(open("data/segments_" + method_name + ".json"))
    vectors = get_vectors(method_name, segments)

    for question in questions:
        positions = []
        for i in range(len(segments)):
            if segments[i]["video_id"] == question["video_id"]:
                positions.append(i)
        video_segments = [segments[i] for i in positions]
        video_vectors = vectors[positions]

        bm25_index = BM25Okapi([split_words(segment["text"]) for segment in video_segments])
        bm25_scores = list(bm25_index.get_scores(split_words(question["query"])))

        query_vector = model.encode([question["query"]], normalize_embeddings=True)[0]
        minilm_scores = list(video_vectors @ query_vector)

        bm25_squashed = squash(bm25_scores)
        minilm_squashed = squash(minilm_scores)
        hybrid_scores = []
        for i in range(len(video_segments)):
            hybrid_scores.append(alpha * bm25_squashed[i] + (1 - alpha) * minilm_squashed[i])

        all_scores = {"bm25": bm25_scores, "minilm": minilm_scores, "hybrid": hybrid_scores}
        for ranker in ranker_names:
            kept = ranked_without_duplicates(all_scores[ranker], video_segments)
            for rule_name in hit_rules:
                place = first_hit_place(kept, question["ranges"], rule_name)
                first_hits[rule_name][(method_name, ranker)].append(place)


def reciprocal_ranks(hit_list):
    values = []
    for hit in hit_list:
        if hit is None:
            values.append(0.0)
        else:
            values.append(1.0 / hit)
    return values


def found_within(hit_list, cutoff):
    values = []
    for hit in hit_list:
        if hit is not None and hit <= cutoff:
            values.append(1.0)
        else:
            values.append(0.0)
    return values


metric_values = {}
for rule_name in hit_rules:
    metric_values[rule_name] = {"MRR": {}, "Recall@1": {}, "Recall@5": {}}
    for pairing in first_hits[rule_name]:
        hit_list = first_hits[rule_name][pairing]
        metric_values[rule_name]["MRR"][pairing] = reciprocal_ranks(hit_list)
        metric_values[rule_name]["Recall@1"][pairing] = found_within(hit_list, 1)
        metric_values[rule_name]["Recall@5"][pairing] = found_within(hit_list, 5)


def show_table(title, values):
    print()
    print(title)
    print("%-10s %8s %8s %8s %8s" % ("", "bm25", "minilm", "hybrid", "row avg"))
    for method_name in segment_methods:
        cell_means = []
        for ranker in ranker_names:
            cell_means.append(np.mean(values[(method_name, ranker)]))
        print("%-10s %8.3f %8.3f %8.3f %8.3f" % (method_name, cell_means[0], cell_means[1], cell_means[2], np.mean(cell_means)))
    column_means = []
    for ranker in ranker_names:
        total = 0
        for method_name in segment_methods:
            total += np.mean(values[(method_name, ranker)])
        column_means.append(total / len(segment_methods))
    print("%-10s %8.3f %8.3f %8.3f" % ("col avg", column_means[0], column_means[1], column_means[2]))


def bootstrap_spreads(values, rounds):
    query_count = len(questions)
    segmentation_spreads = []
    ranker_spreads = []
    for round_number in range(rounds):
        picks = []
        for k in range(query_count):
            picks.append(random.randrange(query_count))
        grid = {}
        for pairing in values:
            total = 0
            for pick in picks:
                total += values[pairing][pick]
            grid[pairing] = total / query_count
        row_means = []
        for method_name in segment_methods:
            row_means.append(np.mean([grid[(method_name, ranker)] for ranker in ranker_names]))
        column_means = []
        for ranker in ranker_names:
            column_means.append(np.mean([grid[(method_name, ranker)] for method_name in segment_methods]))
        segmentation_spreads.append(max(row_means) - min(row_means))
        ranker_spreads.append(max(column_means) - min(column_means))
    return segmentation_spreads, ranker_spreads


random.seed(410)
for rule_name in hit_rules:
    print()
    print("==========", rule_name.upper(), "HIT RULE ==========")
    for metric_name in ["MRR", "Recall@1", "Recall@5"]:
        show_table(metric_name + " (" + rule_name + ")", metric_values[rule_name][metric_name])

    for metric_name in ["MRR", "Recall@1", "Recall@5"]:
        segmentation_spreads, ranker_spreads = bootstrap_spreads(metric_values[rule_name][metric_name], 1000)
        print()
        print(metric_name, rule_name, "gap between best and worst segmentation (rows):", round(np.mean(segmentation_spreads), 3),
              "95% interval", np.round(np.percentile(segmentation_spreads, [2.5, 97.5]), 3))
        print(metric_name, rule_name, "gap between best and worst ranker (columns):", round(np.mean(ranker_spreads), 3),
              "95% interval", np.round(np.percentile(ranker_spreads, [2.5, 97.5]), 3))

with open("results_per_query.csv", "w", encoding="utf-8") as out_file:
    header = ["query", "video_id"]
    for rule_name in hit_rules:
        for method_name in segment_methods:
            for ranker in ranker_names:
                header.append(rule_name + "_" + method_name + "_" + ranker)
    out_file.write(",".join(header) + "\n")
    for i in range(len(questions)):
        row = ['"' + questions[i]["query"] + '"', questions[i]["video_id"]]
        for rule_name in hit_rules:
            for method_name in segment_methods:
                for ranker in ranker_names:
                    row.append(str(first_hits[rule_name][(method_name, ranker)][i]))
        out_file.write(",".join(row) + "\n")
print()
print("saved results_per_query.csv")