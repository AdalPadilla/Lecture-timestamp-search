import json

lecture_ids = ["ZA-tUyM_y7s", "xAcTmDO6NTI", "F0WoVEr0-44"]

for video_id in lecture_ids:
    with open("data/" + video_id + ".json") as in_file:
        saved = json.load(in_file)
    readable = []
    for line in saved["lines"]:
        text = line["text"].strip()
        if text.startswith("[") and text.endswith("]"):
            continue
        minutes = int(line["start"] // 60)
        seconds = int(line["start"] % 60)
        readable.append("[%02d:%02d] %s" % (minutes, seconds, text))

    with open("data/readable_" + video_id + ".txt", "w", encoding="utf-8") as out_file:
        out_file.write("\n".join(readable))
    print(video_id, len(readable), "lines")
