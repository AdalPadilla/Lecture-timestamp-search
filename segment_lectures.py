import json
import re

lecture_ids = ["ZA-tUyM_y7s", "xAcTmDO6NTI", "F0WoVEr0-44"]
window_seconds = 30


def sentence_segments(video_id, lines, lecture_end):
    full_text = ""
    line_offsets = []
    for line in lines:
        line_offsets.append((len(full_text), line["start"]))
        full_text = full_text + line["text"] + " "

    sentences = []
    for match in re.finditer(r"[^.!?]+[.!?]*", full_text):
        sentence_text = match.group().strip()
        if sentence_text == "":
            continue
        sentence_time = 0
        for offset, line_time in line_offsets:
            if offset <= match.start():
                sentence_time = line_time
        sentences.append((sentence_time, sentence_text))

    segments = []
    current_words = []
    current_start = sentences[0][0]
    for sentence_time, sentence_text in sentences:
        if len(current_words) > 0 and sentence_time - current_start >= window_seconds:
            segments.append({"video_id": video_id, "start": current_start, "end": sentence_time, "text": " ".join(current_words)})
            current_words = []
            current_start = sentence_time
        current_words.append(sentence_text)
    segments.append({"video_id": video_id, "start": current_start, "end": lecture_end, "text": " ".join(current_words)})
    return segments


def load_lecture(video_id):
    with open("data/" + video_id + ".json") as in_file:
        saved = json.load(in_file)

    cleaned = []
    for line in saved["lines"]:
        text = re.sub(r"\[[^\]]*\]", " ", line["text"])
        text = re.sub(r"^\s*[A-Z][A-Z0-9 .'\-]+:\s*", "", text)
        text = " ".join(text.split())
        if text == "":
            continue
        cleaned.append({"text": text, "start": line["start"]})
    last_line = saved["lines"][-1]
    return cleaned, last_line["start"] + last_line["duration"]


def window_segments(video_id, lines, lecture_end, stride):
    segments = []
    window_start = 0
    while window_start < lecture_end:
        pieces = []
        for line in lines:
            if line["start"] >= window_start and line["start"] < window_start + window_seconds:
                pieces.append(line["text"])
        if len(pieces) > 0:
            segments.append({"video_id": video_id, "start": window_start, "end": window_start + window_seconds, "text": " ".join(pieces)})
        window_start = window_start + stride
    return segments


all_segments = {"fixed": [], "sliding": [], "sentence": []}

for video_id in lecture_ids:
    lines, lecture_end = load_lecture(video_id)
    all_segments["fixed"] += window_segments(video_id, lines, lecture_end, 30)
    all_segments["sliding"] += window_segments(video_id, lines, lecture_end, 15)
    all_segments["sentence"] += sentence_segments(video_id, lines, lecture_end)

for method_name in all_segments:
    segments = all_segments[method_name]
    with open("data/segments_" + method_name + ".json", "w") as out_file:
        json.dump(segments, out_file, indent=2)

    total_seconds = 0
    total_words = 0
    for segment in segments:
        total_seconds += segment["end"] - segment["start"]
        total_words += len(segment["text"].split())
    print(method_name)
    print("  segments:", len(segments))
    print("  avg seconds:", round(total_seconds / len(segments), 1))
    print("  avg words:", round(total_words / len(segments), 1))
    print("  example:", segments[40]["start"], segments[40]["text"][:120])
