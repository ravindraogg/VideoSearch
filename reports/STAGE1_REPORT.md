# Stage 1 Â· Find the moment

## Footage and sampling

Both supplied files are H.264 MP4s with a zero start time, 1920Ã—1080 resolution, 30 FPS and 60.000 s duration. A sequential OpenCV pass returned all 1,800 declared frames in each. The final frame starts at 59.967 s. Visual inspection at six-second intervals showed continuous fixed-camera scenes. V1 contains an indoor seating area with windows, several benches and people. V2 overlooks parked vehicles and moving subjects outdoors.

A closer one-second inspection of V2 shows the bus entering from the left around 13 s and clearing the foreground around 24 s. A cyclist crosses from left to right around 28â€“36 s. Later, a pedestrian comes into view on the right, passes the red vehicle and walks left across the foreground, clearly visible around 47â€“59 s. These observations were made from decoded images. The retrieval code receives only the query text and indexed image vectors.

## Retrieval

OpenCV decodes each clip sequentially. The sampler compares frame presentation time against a uniform grid with a half-frame tolerance and includes the last decoded frame. When the backend lacks a usable presentation timestamp, it uses decoded frame position divided by the reported FPS. The fallback assumes constant frame rate.

The OpenAI CLIP ViT-B/32 processor resizes, center-crops and normalizes RGB images. The image encoder processes batches of eight. Its paired tokenizer and text encoder map each query into the same 512-dimensional space. We L2-normalize both vectors, so their dot product is cosine similarity. One NumPy matrix-vector multiplication ranks the entire collection. The highest score wins for each positive query.

The persistent index consists of a float32 vector matrix, a JSON manifest and JPEG previews of the uncropped sampled frames. Search can render evidence directly from these previews. The model cache is a separate runtime dependency. The baseline uses pretrained weights without training, object detection, temporal features or a rejection threshold.

## Experiment and measurements

CLIP model revision is 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268. Execution used CPU with four PyTorch threads on Python 3.13.5.

The 1 FPS run embedded 122 frames in 140.732 s and occupied 7,747,962 bytes. The 2 FPS run embedded 242 frames in 152.208 s and occupied 15,362,624 bytes. Both decoded 3,600 frames. Times include cached model loading, decoding, encoding and index writes. Model downloads are excluded. Index sizes include the manifest, vectors and previews.

At 1 FPS, Q01–Q05 selected 47, 20, 34, 11 and 19 seconds respectively. At 2 FPS, the cyclist is still clearly visible at the winning 35.5 s frame. Both grids cover the major observed moving events. We chose the 0.5 s interval to provide finer candidate coverage for an additional 11.5 s in these runs. This is a coverage choice, without a demonstrated accuracy improvement.

Warm query latency averaged 373.75 ms across five queries after loading the model and index and performing one warm-up query. It includes tokenization, text inference, normalization, similarity computation and argmax. JSON writes and contact-sheet rendering are excluded. Individual timings are in search_metrics.json.

## Results and visual review

| Query | Clip | Seconds | Cosine | Review |
|---|---|---:|---:|---|
| Q01 | V1 | 47.000 | 0.288750 | Multiple rows of indoor benches visible. |
| Q02 | V2 | 18.500 | 0.294341 | Large white bus visible in foreground. |
| Q03 | V2 | 35.500 | 0.292628 | Cyclist visible between parked vehicles. |
| Q04 | V1 | 8.500 | 0.268728 | Person seated on pink bench by windows. |
| Q05 | V2 | 47.000 | 0.293010 | Pedestrian walking across foreground after bus and cyclist leave. |

All five returned frames visually support their main subject descriptions at 2 FPS. This is a manual review of five development queries, without independent ground-truth labels or a generalization accuracy estimate.

At 1 FPS, Q05 failed (`V2`, `19.000 s`, cosine `0.222010`), returning a frame with the bus explicitly mentioned in the query rather than the later pedestrian sequence. Even though the 2 FPS run selects `47.000 s` where the pedestrian is present, frame-level similarity cannot reliably establish motion direction or before/after order.

## Validation and limitations

Automated synthetic-video tests check first and final frame sampling, timestamps, normalized vectors, ordered query IDs, successful search after deletion of the source video, invalid media and missing indexes. The checkpoint checker verifies all saved vectors, timestamps, answer membership and previews. Indexing and real query search execute in separate Python processes.

Small subjects lose detail during CLIP resizing. The default center crop can remove peripheral evidence. Corrupt videos with a readable prefix produce a warning and an index of that prefix. A decoder failure terminates that clip. Missing FPS or entirely unreadable clips abort indexing. Variable-frame-rate timestamps depend on OpenCV backend support. Long queries are truncated to CLIP's token limit. Scores are uncalibrated.
