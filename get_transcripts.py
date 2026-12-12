import json
import os
from youtube_transcript_api import YouTubeTranscriptApi

lecture_ids = ["ZA-tUyM_y7s", "xAcTmDO6NTI", "F0WoVEr0-44"]
def save_lecture(video_id):
    api = YouTubeTranscriptApi()
    transcript = api.fetch(video_id)

    lines = []
    for snippet in transcript:
        cleaned_text = snippet.text.replace("\n", " ")
        lines.append({"text": cleaned_text, "start": snippet.start, "duration": snippet.duration})
    auto_made = transcript.is_generated

    with open("data/" + video_id + ".json", "w") as out_file:
        json.dump({"video_id": video_id, "is_generated": auto_made, "lines": lines}, out_file, indent=2)
    return lines, auto_made
if not os.path.exists("data"):
    os.makedirs("data")
for video_id in lecture_ids:
    try:
        lines, auto_made = save_lecture(video_id)
    except Exception as problem:
        print(video_id, "FAILED:", problem)
        continue
    last_line = lines[-1]
    minutes = (last_line["start"] + last_line["duration"]) / 60
    print(video_id)
    print("  caption lines:", len(lines))
    print("  length in minutes:", round(minutes, 1))
    print("  auto generated:", auto_made)
    for line in lines[:3]:
        print("  ", round(line["start"], 1), line["text"])
