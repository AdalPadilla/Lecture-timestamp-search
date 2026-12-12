# Lecture Timestamp Search

This project is a search engine for lecture videos. Type in a topic and the project gives you back the timestamps (as links) when that topic is talked about. It poses an interesting research question - does how a transcript is split up have more impact than what ranking algorithm you use? It does this by testing out 3 different ways to do the splitting combined with 3 different rankers (for a total of 9), using a hand labelled set of queries.

The tool uses 3 intro CS lectures all with hand-written captions:

* MIT 6.006 Lecture 1 - Algorithms and Computation (video ID: ZA-tUyM_y7s, 45.5 mins)
* MIT 6.100L Lecture 1 - Introduction to CS and Programming using Python (xAcTmDO6NTI, 63.3 mins)
* Harvard CS50 Lecture 0 (F0WoVEr0-44, 70.5 mins)

## To use the tool

This project needs python 3.9+. Use `pip install -r requirements.txt` to get the necessary libraries. Then run the following python files in order: `get_transcripts.py`; `segment_lectures.py`; `make_readable.py` and finally `evaluate.py`. The transcripts are downloaded (`get_transcripts.py`) into the data folder. Then the transcripts are cleaned up and cut into 3 different ways (`segment_lectures.py` - the output files are `segments_fixed.json`, `segments_sliding.json` and `segments_sentence.json`). Then `make_readable.py` creates a timestamped transcript for each lecture (this was used for labelling). Finally, the `evaluate.py` file runs all 9 combinations vs the labels (`labels.txt`) and prints out some nice tables and creates `results_per_query.csv`.

Note that the `get_transcripts.py` should be run on your local machine as youtube seems to block the request for the transcript from the cloud server. When you run `evaluate.py` for the first time it will download the minilm model (which is ~90mb). This gets embedded into each segment. These embeddings are stored in the `data/vectors_*.npy` files - so future runs are much quicker. If you rerun the `segment_lectures.py`, make sure to delete these files. The Huggingface warning regarding un-authenticated requests can be ignored. After the model is downloaded, it can be hidden by setting `HF_HUB_OFFLINE=1`.

To start the demo use `streamlit run demo_app.py` - this opens up a webpage in your browser allowing you to pick one or all the lectures, enter a query and see the top 5 results (which are youtu.be links to the right spot in the video). Even if the topic isn't actually covered in the lecture, the top 5 will be returned.

The `labels.txt` file has one line per query in the format: `query | video id | start | end` (with the times being in min:sec). If a topic is covered more than once, there will be one line per location but with the same query. There are 30 queries in total over 35 lines.

## How it's Implemented

The captions are downloaded via the youtube-transcript-api. They contain the text, the start time and the duration of each line. The cleaning process removes the sounds e.g. [SQUEAKING] and the speakers e.g. ANA BELL:. There is no need to add any punctuation as the captions already have this.

Each segment contains the text, start time, end time and the video id. For all 3 methods the aim is to get around 30 second segments but the difference is in how the transcript is broken up. Fixed gives 360 segments averaging 81 words. Sliding gives 30 second windows moving 15 seconds each time, giving 718 segments. Sentences give 317 segments, averaging 33.7 seconds (and 92 words - 12% more).

The query is searched only in its own lecture. BM25 does keyword matching (rank_bm25 package). MiniLM does semantic matching by embedding the segments and the query (all-MiniLM-L6-v2) and scoring on cosine similarity. The hybrid ranker does min-max normalisation on both and then combines them equally (alpha = 0.5).

Overlaps are removed from the ranking - this only really affects the sliding window.

For each query, and each combination, the evaluation looks at the rank of the first correct segment. There are 2 rules on what is correct. The first is if the segment overlaps the label (this is the lenient version). The second is if the start of the segment is within 5 secs of the start of the label (closer to what would happen in real life - the user would want the link to take them to the start of the subject matter). The metrics used are MRR (average of 1 over the rank of the first correct result) and the recalls (recall@1 and recall@5). In order to compare the effects, the script finds the difference between the best and the worst (for segmentation and for rankers) with 95% bootstrap confidence interval.

## Results

The hybrid ranker was the best in all cases (under both the rules). Under the lenient rule the ranker seemed to make more difference (the gap in MRR was 0.078 vs 0.034 for the segmentation). The best combo was the sliding + hybrid (MRR = 0.918). Under the strict rule the segmentation seemed to make more difference (the MRR gap was 0.093 vs 0.086 and the recall@1 gap was 0.161 vs 0.108). Most of this was due to the sentences (which gave an MRR of 0.760 vs 0.851 for fixed). Again, the answer depends on how accurate the timestamps need to be. All the CI's overlap and so with 30 queries it isn't clear which is better. The demo uses the fixed + hybrid (as this was the best under the strict rule (MRR=0.896) and only 0.017 worse under the lenient).

## Limitations

There were only 30 queries and 3 lectures (less than the 50ish originally planned) and one labeler no agreement. Also, the queries were written from the transcript (so this may favour the BM25). There were 3 extra label-ranges added (to account for topics which were discussed in more than one place). Under the lenient rule the recall@5 is pretty close to max and therefore doesn't differentiate between the combinations. The hybrid alpha wasn't tuned. Each query has an answer in its lecture i.e. the system isn't being tested on whether it knows there isn't anything there. The strict-rule is sensitive to the exact timing (start-time) of the label.

## AI Disclosure

Throughout this project, our team utilized Claude as an AI assistant to support various stages of development, including project planning, Python script development, query generation, evaluation methods, and README documentation.

Our team was actively involved throughout the development process, selecting the lectures, defining the project scope, implementing and testing the code, debugging errors, and reviewing the results. We also made the final decisions regarding the evaluation criteria, interpretation of results, project conclusions, and demo selection. AI served as a supplementary tool to assist our development process, while our team maintained responsibility for the project's direction, technical decisions, and final deliverables.
