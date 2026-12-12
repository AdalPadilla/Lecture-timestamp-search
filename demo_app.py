import json
import numpy as np
import re
import streamlit as st
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

lecture_names = {
    "ZA-tUyM_y7s": "MIT 6.006 - Algorithms and Computation",
    "xAcTmDO6NTI": "MIT 6.100L - Intro to CS and Python",
    "F0WoVEr0-44": "CS50 - Introduction (Harvard)",
}
alpha = 0.5
results_to_show = 5


@st.cache_resource
def load_everything():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    segments = json.load(open("data/segments_fixed.json"))
    vectors = np.load("data/vectors_fixed.npy")
    return model, segments, vectors


def squash(scores):
    low = min(scores)
    high = max(scores)
    if high == low:
        return [0.0 for score in scores]
    return [(score - low) / (high - low) for score in scores]


def split_words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def clock_text(total_seconds):
    minutes = int(total_seconds // 60)
    seconds = int(total_seconds % 60)
    return "%d:%02d" % (minutes, seconds)


def search(query_text, video_choice):
    model, segments, vectors = load_everything()

    positions = []
    for i in range(len(segments)):
        if video_choice == "all" or segments[i]["video_id"] == video_choice:
            positions.append(i)
    chosen_segments = [segments[i] for i in positions]

    bm25_index = BM25Okapi([split_words(segment["text"]) for segment in chosen_segments])
    bm25_scores = list(bm25_index.get_scores(split_words(query_text)))

    query_vector = model.encode([query_text], normalize_embeddings=True)[0]
    minilm_scores = list(vectors[positions] @ query_vector)

    bm25_squashed = squash(bm25_scores)
    minilm_squashed = squash(minilm_scores)
    combined = []
    for i in range(len(chosen_segments)):
        combined.append(alpha * bm25_squashed[i] + (1 - alpha) * minilm_squashed[i])

    order = sorted(range(len(chosen_segments)), key=lambda i: combined[i], reverse=True)
    top_hits = []
    for i in order[:results_to_show]:
        top_hits.append(chosen_segments[i])
    return top_hits


st.title("Lecture timestamp search")

menu_options = ["All lectures"]
for video_id in lecture_names:
    menu_options.append(lecture_names[video_id])
lecture_choice = st.selectbox("Search in", menu_options)

video_choice = "all"
for video_id in lecture_names:
    if lecture_names[video_id] == lecture_choice:
        video_choice = video_id

query_text = st.text_input("What topic are you looking for?")

if query_text.strip() != "":
    for hit in search(query_text, video_choice):
        link = "https://youtu.be/" + hit["video_id"] + "?t=" + str(int(hit["start"]))
        st.markdown("**[" + lecture_names[hit["video_id"]] + " at " + clock_text(hit["start"]) + "](" + link + ")**")
        st.write(hit["text"][:300] + "...")
