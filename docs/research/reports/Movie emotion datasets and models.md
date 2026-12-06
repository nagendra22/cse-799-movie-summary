# Open features unlock emotion inference beyond REELMO

The evidence in the notes points the same way for both goals: replace REELMO's unreproducible features with open ones you extract yourself, keep the encoders frozen (use the big model as-is, train only a small model on top), and treat fine-tuning as a late, modest extra. Your +0.252 is not a weak result for this problem. The best published systems for second-by-second viewer emotion on unseen films score about 0.28 to 0.35 on the easier two-number task of valence and arousal ([GLA, MediaEval 2018](https://arxiv.org/pdf/1911.12361)), and nobody has published a prediction result on REELMO at all. For a new film today, two routes need no video of the REELMO films: retrain on REELMO's own subtitles with an open text model, and ask an open omni model (one that takes audio, video and text together) to rate the film zero-shot (with no training on your labels). Neither is proven on full-length films, but both can be scored on REELMO's 59 films before you trust them. For the long term, 59 films is enough for frozen features plus a small head and for a cautious LoRA run, and too small for full fine-tuning to pay off; the real blocker is obtaining the film files, not the data size. LIRIS-ACCEDE, Emo-FilM and Video2Reaction are the useful complements. AffectSeek and EmoVid are both secondary for this project.

Everything below is an option to discuss, with its costs. Nothing here is a decision.

## Short answers to the five questions

| # | Question | Short answer |
|---|---|---|
| 1 | Realistic options today for a film outside the dataset? | (a) Retrain on REELMO subtitles with an open text-embedding model, then run on any subtitled film. (b) Zero-shot ratings from an open omni model on the film's video, audio and subtitles. (c) Blend the two. All should be scored on REELMO first. Expect about 0.2 to 0.3 at best, not 0.5. |
| 2 | Omni features plus fine-tuning on REELMO: is the data too small? | Not too small for frozen omni features plus a small head, or for LoRA. Too small for full fine-tuning to help. In the closest precedent, LoRA added only about 0.02 over a good frozen setup. The main obstacle is that you need the film files. |
| 3 | Better or complementary datasets? | None is better than REELMO for labels. LIRIS-ACCEDE (video you can legally hold, valence and arousal only), Emo-FilM (small, many emotion labels, free video) and Video2Reaction (movie clips, 21 induced emotions) are the useful complements. |
| 4 | What is AffectSeek? | A training-free pipeline of AI agents that finds an emotional moment in a 1 to 30 minute video from a vague text request. It comes with a benchmark called VQAU-Bench. It is not a trained model and not a dataset of viewer ratings. |
| 5 | What is EmoVid? | A dataset of 22,758 clips of about 6 seconds, each with one of eight emotion labels, built mainly to train emotion-controlled video generation. Most labels are machine-made and describe what the clip conveys, not what viewers felt. |

## Terms used in this report

- **Induced emotion**: what the viewer feels while watching. REELMO measures this.
- **Portrayed emotion**: what a character on screen shows through face, voice or words. Most emotion models and datasets measure this instead.
- **Zero-shot**: using a model as it comes, with a written instruction, without training it on your labels.
- **Frozen encoder**: a large pretrained model used only to turn video, sound or text into numbers (features). Its weights are not changed.
- **Head**: the small model you train on top of those features (your ridge or GRU).
- **LoRA**: a cheap form of fine-tuning that trains small add-on matrices inside a large model and leaves the original weights untouched.
- **Full fine-tuning**: updating all the weights of the large model.
- **Omni model**: one model that takes audio, video and text together.
- **Valence and arousal**: two general scales, pleasant versus unpleasant and calm versus excited. Many datasets have only these, not named emotions.

## Your +0.252 already sits in the published range

This matters for both goals, because it sets what "good enough" can mean.

| Task | Result (Pearson r) | Source |
|---|---|---|
| REELMO, 20 emotions, held-out films (your ensemble) | +0.252 | project |
| MediaEval 2018, induced valence / arousal, held-out films, best team | 0.278 / 0.351 | [GLA working note](https://arxiv.org/pdf/1911.12361) |
| LIRIS-ACCEDE continuous, with pre-training on EEV | 0.261 / 0.242 | [EEV paper](https://arxiv.org/html/2001.05488v2) |
| EEV, 15 viewer facial reactions, 1,700 hours of training video | 0.139 mean | [EEV paper](https://arxiv.org/html/2001.05488v2) |
| Zero-shot omni model, short clips ranked against each other | about 0.74 / 0.68 | [E3mo-Bench](https://arxiv.org/html/2608.10796) |

- The numbers split by task. Ranking short, varied clips gives about 0.7. Tracking change second by second inside an unseen long film gives about 0.15 to 0.35. Your task is the second kind.
- No published work predicts REELMO emotion from the film features. The four papers that cite REELMO are neuroscience and physiology studies ([Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1038/s41597-025-05159-6/citations?fields=title,year,venue)). A clean write-up of your result would be the first benchmark.
- The REELMO authors publish no extraction code. Their repository only reads the precomputed features ([GitHub](https://github.com/giacomohandjaras/REELMO)).
- Against the project's ceiling of 0.67, the model reaches about 38% (0.252 / 0.67). The best brain-response model in a similar setting reaches about 54% of its ceiling ([TRIBE](https://arxiv.org/html/2507.22229)). The same fraction here would be about 0.36. This is an estimate of an upper-range target, not a forecast.
- One research note computes the ceiling as 0.73 using a different formula. The exact definition behind 0.67 should be confirmed.

A working definition of "good enough" for a new film, offered for discussion: the route scores at least about 0.2 on REELMO films it was not trained on, it beats predict-the-mean, and the biggest peaks for the best emotions fall in scenes a person would agree with.

## Question 1: three routes work today without the REELMO videos

**Short answer.** Retrain on subtitles with open embeddings, or rate the new film zero-shot with an omni model, or blend both. Each can be tested on REELMO before use.

| Option | What it is | Needs | Evidence | Main risk |
|---|---|---|---|---|
| A. Text-only retrain | Re-embed REELMO's subtitles with an open text model, refit ridge and GRU, apply to any film with a subtitle file | Nothing new. Minutes of compute | Replaces the retired GPT-3 Curie embedding. Your words-only ridge with Curie scores +0.151 | Drops sound, your strongest input (+0.185). Silent in scenes without dialogue |
| B. Zero-shot omni model | Give an omni model each 30-second window (video, audio, subtitle text) and ask for the 20 emotions as numbers | The new film as a video file. Setup time on the Thor | Best open model scores 60% on induced-emotion questions and about 0.7 on short-clip valence and arousal ([E3mo-Bench](https://arxiv.org/html/2608.10796)) | Not tested against continuous ratings on any full-length live-action film |
| C. Blend A and B | Average the two outputs after smoothing | Both of the above | Ensembling helped in your project and in E3mo-Bench's five-model committee ([E3mo-Bench](https://arxiv.org/html/2608.10796)) | Only as good as its parts |
| D. Approximate REELMO's own features | Run public VGG-19 and VGGish on the new film and feed your current model | The new film, plus at least one REELMO film to check the match | None. Preprocessing is unpublished | Unverified. Feature mismatch could silently lower accuracy |
| E. Ready-made emotion classifiers | A text emotion classifier (GoEmotions) on subtitle lines, or EmoNet on frames, used as extra inputs to ridge | Nothing new for text | No source shows transfer to full films | GoEmotions scores what characters say (portrayed). EmoNet sees single frames only |

### Option A in more detail

- It works because REELMO ships the subtitle text, so no video is needed.
- It removes the feature-mismatch problem: the same code produces the features for training and for the new film.
- A cheap upgrade is to give the text model about 1,000 words of preceding dialogue. In brain-response prediction, accuracy kept rising up to 1,024 words of context ([TRIBE](https://arxiv.org/html/2507.22229)). Whether this helps emotion ratings is untested.
- Which open embedding model is best was not researched. Your existing cross-validation can settle it quickly.
- Honest limit: this route is unlikely to match your all-inputs result, because sound and picture are missing. Whether it matches or beats the Curie words-only +0.151 is unknown until run.

### Option B in more detail

- **Which model.** Qwen3-Omni-30B-A3B is open under Apache 2.0 ([technical report](https://arxiv.org/pdf/2509.17765)) and was the best model on induced-emotion questions, ahead of a proprietary model ([E3mo-Bench](https://arxiv.org/html/2608.10796)). MiniCPM-o 4.5 is a smaller open alternative ([model card](https://huggingface.co/openbmb/MiniCPM-o-4_5/resolve/main/README.md?download=true)).
- **Why to be cautious.** In a study of portrayed emotion, accuracy fell from 0.69 on acted lab clips to 0.35 to 0.47 on real-world video, and scores clustered near the middle of the scale ([Licht 2025](https://arxiv.org/html/2512.10882v2)).
- **Zero-shot can be far below a trained model.** On movie clips with 21 induced emotions, zero-shot Gemini 2.5 Flash scored 0.274 against 0.616 for LoRA-tuned models ([Video2Reaction](https://arxiv.org/html/2609.01816v1)).
- **Full films are barely tested.** One preprint on three animated films says machine valence ratings "partially tracked" human ones and "depended largely on the movie" ([arXiv 2611.13637](https://arxiv.org/abs/2611.13637)). It gives no correlation in the abstract.
- **Practical handling.** Smooth the outputs over time and standardise per film. The MediaEval winner also smoothed its predictions ([GLA](https://arxiv.org/abs/1911.12361)).
- **A free test.** Run the model on REELMO's subtitles only and compute the same per-movie correlation. That gives a like-for-like number against +0.252 with no training. A full video-and-audio test needs legal copies of some REELMO films.
- **Emotion-specialised models are not a better choice.** Emotion-LLaMA, AffectGPT and similar are trained to read a person's face and voice (portrayed emotion). General omni models do about as well on induced as on portrayed emotion (60.09% versus 61.42% for Qwen3-Omni, [E3mo-Bench](https://arxiv.org/html/2608.10796)).

### Compute on the Jetson Thor (estimates, not measurements)

| Route | Time for a 2-hour film | Note |
|---|---|---|
| Text-only (A, E) | Seconds to minutes | Negligible |
| 7B to 9B omni model | About 20 minutes to 2 hours | Estimate |
| Qwen3-Omni-30B | About 1 to 4 hours | Estimate. Memory need is unverified and could be tight |

- NVIDIA lists a 7B vision-language model at 45 tokens per second on the Thor ([Jetson benchmarks](https://developer.nvidia.com/embedded/jetson-benchmarks)). An independent retest found about 16 ([blog](https://multimodalflow.net/en/blog/jetson-thor-official-benchmark-vs-real-deploy/)).
- No Thor benchmark exists for any omni model. Software setup for audio plus video input on the Thor is the more likely source of delay. Read `docs/thor.md` first.
- A cloud model such as Gemini removes the compute question but means uploading a copyrighted film. That is a choice for you and your supervisor.

## Question 2: 59 films suits frozen features, with LoRA as a late extra

**Short answer.** Yes, an omni model can be used to extract features and then be adapted on REELMO. The data is not too small for that. But the evidence says most of the gain comes from better frozen features and ensembling, and LoRA adds a little on top. All of it except the text step needs the film files.

### The closest precedent

Algonauts 2025 asked teams to predict brain responses to films from 65 hours of training video. This is a different target from emotion ratings, so treat it as suggestive, not proof.

- No top team trained its own feature extractor. All used frozen pretrained video, audio and language models ([winners' report](https://arxiv.org/html/2508.10784v1)).
- A head with only linear layers came fourth, within 0.001 of second place. The report concludes architecture mattered little and ensembling decided the ranking ([winners' report](https://arxiv.org/html/2508.10784v1)).
- The winner combined three separate encoders: text, audio and video. Each alone scored 0.22 to 0.25, all three 0.31 ([TRIBE](https://arxiv.org/html/2507.22229)).
- Your current features (VGG-19, VGGish, GPT-3 Curie) are much older than anything those teams used. Replacing the features is the best-supported step.

### Frozen versus LoRA versus full fine-tuning

One late-2026 paper compared them directly on a 30B omni model (Qwen3-Omni) at this data scale ([brain-lora repository](https://github.com/zfying/brain-lora)):

| Setup | Score on unseen films |
|---|---|
| Frozen features, linear head | 0.187 |
| Frozen features, better head | 0.212 |
| LoRA, linear head | 0.222 |
| LoRA, better head | 0.228 |

- Improving the head on frozen features gained more (0.187 to 0.212) than adding LoRA on top (0.212 to 0.228).
- Full fine-tuning did not beat LoRA and generalised worse to new films ([BrainLoRA paper](https://arxiv.org/html/2610.26802)).
- Training was one epoch. One Algonauts team reported LoRA overfitting after about three epochs ([report](https://arxiv.org/pdf/2510.06235), from a search snippet only).
- Carried over to your +0.25, the LoRA step would be worth roughly +0.02. This is an estimate, transferred from brain data to emotion.
- LoRA has worked for induced emotion on clips: 7B models with rank-8 LoRA beat classic baselines on Video2Reaction ([paper](https://arxiv.org/html/2609.01816v1)).

### A ladder of steps, cheapest first

| Step | What | Needs film files? | Cost on the Thor |
|---|---|---|---|
| 0 | Keep REELMO features. Add many GRU seeds, modality dropout (randomly hide one input type in training), per-emotion ensemble weights | No | Hours |
| 1 | Re-embed subtitles with an open language model and long context | No | Hours |
| 2 | Build and test the whole extraction pipeline on Emo-FilM | Free Creative Commons films | Days of work, little compute |
| 3 | Frozen separate encoders on REELMO films (for example V-JEPA 2 for video, Whisper or Wav2Vec-BERT for audio, an open language model for text), then ridge and a small head | Yes, once | About a day (estimate) |
| 4 | Add frozen omni-model features and combine with step 3 | Yes, once | About a day (estimate) |
| 5 | LoRA on the omni model, one epoch, 5 folds grouped by movie | Yes, during training | 1 to 2 days per fold (estimate) |
| 6 | Pre-train on Video2Reaction first, then step 5 | Yes | Uncertain |
| Not supported by evidence | Full fine-tuning | Yes | Large |

- Steps 0 and 1 are the same work as immediate option A, so the two goals share a start.
- Features are extracted once and cached. After that, experiments run in minutes, as your ridge and GRU do now.
- No step has been validated on continuous induced emotion in full-length films. The ladder rests on brain-response results and clip-level emotion results.
- Pre-training on a larger emotion set helped most when the target had 500 to 1,000 clips and added about 0.01 at 5,000 ([Video2Reaction](https://arxiv.org/html/2609.01816v1)). REELMO has about 11,400 thirty-second windows, so expect a small gain, if any.

### The real blocker: film files

- REELMO lists a source for each film: 55 Amazon product codes and 5 streaming-only titles, with start and end times for each run and first and last frame pictures ([movie_frames PDF](https://github.com/giacomohandjaras/REELMO/blob/main/movie_frames/movie_frames_v1.0.pdf)).
- The films were shown dubbed in Italian ([REELMO article](https://pmc.ncbi.nlm.nih.gov/articles/PMC12081935/)). A matching copy needs the Italian audio track.
- Editions differ in length and frame rate. Alignment can be checked by recomputing a cheap shipped feature (brightness, sound spectrum) on your copy and matching it to REELMO's per-second values.
- A staged approach lowers the cost: obtain 5 to 10 films, confirm alignment, and measure whether modern features beat the shipped ones before obtaining the rest.
- Copying purchased discs or capturing streams for research is a legal question that varies by country. It needs advice from your university. This report is not legal advice.

**Side note on turning points.** No published work trains emotion and turning points together in one model. With that work now in a separate repository, the low-risk link is to pass predicted emotion curves to it as inputs, not to share a model.

## Question 3: no dataset beats REELMO, but three complement it

**Short answer.** REELMO is the largest set of continuous, induced, named-emotion ratings on full films. Its weakness is that it ships no video. The complements below each fix one weakness.

| Dataset | Size | Labels | Induced? | Video obtainable? | Use for you |
|---|---|---|---|---|---|
| REELMO | 60 films, about 100 hours | 20 emotions, 1 per second, 10 raters | Yes | No | Target labels |
| LIRIS-ACCEDE / MediaEval 2018 | 66 films, 35 h 45 min | Valence, arousal, fear intervals, 1 per second, 3 to 5 raters | Yes | Yes, signed agreement by email | Only sizeable set where video and continuous induced labels can both be held |
| Emo-FilM | 14 short films, about 2.5 hours | 50 items including discrete emotions, 1 per second, 4 raters per item | Yes | Yes, Creative Commons | Free pipeline prototype and outside test |
| Video2Reaction | 10,348 clips from 1,545 films | 21 emotions per clip, derived from YouTube comments by AI | Yes, by proxy | Not checked | Pre-training for the LoRA step |
| COGNIMUSE | 12 half-hour Hollywood clips | Valence, arousal | Yes (also "intended") | Buy the films | Small add-on |
| EEV | Public part: 5,153 videos, 370 hours | 15 viewer facial reactions | Yes, by proxy (faces) | YouTube links, which decay | Noisy pre-training |
| DyEmo-movieDanmu | 102 full films, 198 hours | Emotions inferred from timed viewer comments | Yes, by proxy | No | Watch. Label release unclear |
| VEATIC, MovieGraphs, MER/MERR | Clips | Character emotion | No, portrayed | Varies | Not a substitute |

Sources: [REELMO](https://pmc.ncbi.nlm.nih.gov/articles/PMC12081935/), [MediaEval 2018 overview](https://ceur-ws.org/Vol-2283/MediaEval_18_paper_4.pdf), [LIRIS-ACCEDE page](https://www.interdigital.com/data_sets/liris-accede), [Emo-FilM](https://pmc.ncbi.nlm.nih.gov/articles/PMC12019557/), [Video2Reaction](https://arxiv.org/html/2609.01816v1), [COGNIMUSE](https://arxiv.org/pdf/1909.06957), [EEV](https://arxiv.org/abs/2001.05488), [DyEmo-movieDanmu](https://github.com/ncclab-sustech/DyEmo-movieDanmu), [VEATIC](https://veatic.github.io/).

### For the immediate goal

- No other dataset gives a ready model for 20 emotions on a new film. No downloadable trained model was found for any MediaEval, EEV or COGNIMUSE system.
- LIRIS-ACCEDE offers an outside check. MediaEval's fear intervals can test your "fear" output on films REELMO never saw. This needs features extracted from those videos.

### For the long-term goal

- **LIRIS-ACCEDE.** It is about one third of REELMO's film hours. Access means a signed agreement sent from an institutional email address, with up to a week's wait ([LIRIS-ACCEDE page](https://www.interdigital.com/data_sets/liris-accede)). Its films are independent Creative Commons productions, not Hollywood.
- **Emo-FilM.** Its films come from LIRIS-ACCEDE, so the same footage has both named emotions and valence and arousal. Rater agreement is r 0.38 to 0.39 ([Emo-FilM](https://pmc.ncbi.nlm.nih.gov/articles/PMC12019557/)), close to your split-half figure of +0.37. It is too small to judge final accuracy.
- **Combining label sets.** Two options exist, both unvalidated proposals from the notes. One is to derive valence and arousal curves from REELMO's 20 emotions and share those with LIRIS-ACCEDE. The other is one shared model with a separate output head per dataset. Both require the same input features on every dataset, which again means extracting your own.
- **EEV caution.** Pre-training on EEV did raise LIRIS-ACCEDE scores from 0.216 / 0.223 to 0.261 / 0.242 ([EEV paper](https://arxiv.org/html/2001.05488v2)). But its labels come from an automatic reading of viewers' faces and are noisy.

A small naming point: the REELMO dataset README calls two labels "excitation" and "embarrassment" (Italian ECCITAZIONE and DISAGIO). One note says the article uses "excitement" and "uneasiness". Check this before mapping labels to another dataset.

## Question 4: AffectSeek is an agent pipeline with a benchmark

**Short answer.** AffectSeek takes a 1 to 30 minute video and a vague request, finds the matching emotional moment, names one of 13 emotions and writes a reason. Nothing is trained, so there are no model weights to download.

| Item | Fact |
|---|---|
| Paper | "AffectSeek: Agentic Affective Understanding in Long Videos under Vague User Queries", May 2026 ([arXiv 2605.05640](https://arxiv.org/abs/2605.05640)) |
| What it is | Four cooperating AI agents built from prompts around large cloud models: coordinate, locate, gather evidence, check ([GitHub](https://github.com/TianZhenK/AffectSeek)) |
| Benchmark | VQAU-Bench: 2,976 videos from Bilibili, 16,292 labelled event clips, 13 emotions ([benchmark site](https://tianzhenk.github.io/vqau-bench/)) |
| Video length | Average 293 seconds, maximum 30 minutes |
| Labels | One emotion per event with start and end time. No per-second ratings, no intensity |
| Induced or portrayed | Not stated. Wording leans to portrayed ("emotional expressions", character dialogue and faces) |
| Code | Public, no licence file |
| Data | By signed agreement, academic and non-commercial use |
| Accuracy | Right time span and right emotion together in under 5% of cases at the middle overlap threshold ([paper](https://arxiv.org/html/2605.05640)) |

**Fit with this project.**

- For immediate inference: poor fit as shipped. It answers "where is the moment that matches this request", not "what are the 20 emotion levels each second". It needs video, and its configured models are cloud models ([config](https://github.com/TianZhenK/AffectSeek/blob/main/code/config.py)). The model named in the configuration looks too large for the Thor; that is an inference from its name.
- It has never been shown on a full-length film.
- Reusable idea: the pipeline shape (locate, gather evidence from picture and sound, then check) could be rebuilt around a local model.
- For the long term: VQAU-Bench could teach a model to place emotional events in time. It cannot teach the shape of an induced-emotion curve.

Do not confuse it with: VQAU-Bench (its benchmark), VAD (the earlier dataset its labels come from, not "valence-arousal-dominance"), or AffectGPT and Emotion-LLaMA (trained models for portrayed emotion that it uses as comparisons).

## Question 5: EmoVid is a short-clip dataset for video generation

**Short answer.** EmoVid is 22,758 short clips (about 39 hours) of cartoons, movie scenes and animated stickers, each tagged with one of eight emotions. Its purpose is to train video generators to produce a requested emotion.

| Item | Fact |
|---|---|
| Paper | "EmoVid: A Multimodal Emotion Video Dataset for Emotion-Centric Video Understanding and Generation", AAAI 2026 ([arXiv 2511.11002](https://arxiv.org/abs/2511.11002), [project page](https://zane-zyqiu.github.io/EmoVid/)) |
| Size | 22,758 clips: 13,255 movie, 2,807 animation, 6,696 sticker. Average 6.2 seconds |
| Labels | Amusement, awe, contentment, excitement, anger, disgust, fear, sadness. One per clip |
| How labelled | About 20% of movie and animation clips by three people. The other 80% by a small AI model |
| Label agreement | Low: Fleiss kappa 0.37 (an agreement score where 1 is perfect) |
| Induced or portrayed | Not stated. The paper says each clip "conveys" an emotion, so content emotion, not measured viewer response |
| Access | Request by Google Form. Academic, non-commercial, no redistribution |

Figures are from [the paper](https://arxiv.org/html/2511.11002v1).

**Fit with this project.**

- For immediate inference: none. It is a dataset, and its labelling model is not known to be released.
- For the long term: the movie subset (about 32 hours of real film footage with sound) could serve as a cheap extra clip-classification task at most.
- Mismatches: isolated clips of seconds with no story context, eight single labels against 20 graded ones, mostly machine labels, not viewer ratings.
- If used, check for overlap with REELMO film titles so held-out films are not seen in pre-training. Its film list is not public.

## What we could not verify

- **No full-film evidence.** No study was found that compares zero-shot model ratings with continuous viewer ratings on full-length live-action films.
- **No emotion-specific fine-tuning evidence.** The frozen versus LoRA comparison comes from brain-response data, not emotion ratings.
- **Thor timings.** All are estimates. No omni model has a published Thor benchmark. The memory need of Qwen3-Omni-30B for video was recalled from memory, not read from its model card.
- **Software on the Thor.** Whether omni models build and accept audio plus video input on the Thor was not checked.
- **Feature reproduction.** Whether public VGG-19 and VGGish reproduce REELMO's shipped features is untested.
- **Ceiling definition.** The project uses 0.67. One note derives 0.73. The formula should be confirmed.
- **Papers not opened.** A GPT-4 study rating 48 emotions for video ([bioRxiv](https://www.biorxiv.org/content/10.1101/2025.09.18.677029v1.full.pdf)) could not be read. It is worth reading by hand.
- **MediaEval leaderboard.** The official 2018 table was not retrieved. Figures here come from one team's own paper.
- **Dataset terms.** Licence and video availability for Video2Reaction, label release for DyEmo-movieDanmu, and what the EmoVid form and the VQAU-Bench agreement actually deliver are unverified.
- **Film purchase.** The Amazon product codes were not looked up, so format, price and availability are unknown. Legal rules on copying discs for research were not researched.
- **Label mappings.** All mappings between REELMO's 20 emotions and other label sets are proposals, not published.
- **Recent work.** Citation indexes lag. A REELMO prediction paper posted after about October 2026 could have been missed.

## Recommendations: two routes to discuss

These are options with their costs, not decisions.

### Immediate route (candidate): text-only retrain, with a zero-shot check

| Step | What | Needs | Decides |
|---|---|---|---|
| 1 | Re-embed REELMO subtitles with one or two open text models. Refit ridge and GRU with the existing leave-one-movie-out setup | Hours on the Thor | Whether open embeddings match the Curie words-only +0.151 |
| 2 | Try long dialogue context (about 1,000 words) | Hours | Whether story context helps emotion |
| 3 | Run an omni or language model zero-shot on REELMO subtitles for a few films | A day of setup | A like-for-like zero-shot number against the trained model |
| 4 | On the new film: run the text model. If the video file is available, also run the omni model zero-shot and blend | The film file, 1 to 4 hours (estimate) | A first curve to inspect by eye |

- Why this is the leading candidate: it needs no new data or agreements, it is fully reproducible, and it can be measured on 59 films before use.
- Its cost: it gives up sound and picture in the trained part. Expect a score below your current +0.252.
- Alternative to weigh: option D (approximate VGG-19 and VGGish features) keeps your current model but is unverified and needs at least one REELMO film to check.
- Points to settle with your supervisor: is a lower-scoring but reproducible model acceptable for now, and may a copyrighted film be sent to a cloud model.

### Long-term route (candidate): own features, frozen first, LoRA last

| Stage | What | Needs | Go or stop signal |
|---|---|---|---|
| 1 | Seed ensembles and modality dropout on current features | Nothing new | Small, reliable gain |
| 2 | Prototype extraction on Emo-FilM | Free download | Pipeline runs end to end |
| 3 | Obtain 5 to 10 REELMO films. Check alignment. Compare modern frozen features with shipped ones | Purchases, university legal advice, Italian audio | Modern features beat shipped ones on those films |
| 4 | Extract for all films. Separate encoders first, then omni features | Remaining films, about a day each (estimate) | Clear gain over +0.252 |
| 5 | LoRA, one epoch, 5 folds by movie | Days of Thor time per fold (estimate) | Only if stage 4 shows omni features help |
| 6 | Optional: LIRIS-ACCEDE for outside testing, Video2Reaction for pre-training | Signed agreement, licence check | Small expected gain |

- Why this order: the evidence puts most of the gain in feature choice, head and ensembling, and little in fine-tuning.
- Biggest cost and risk: obtaining and aligning the films lawfully. If that is not possible, a fallback is to train audio and video models on LIRIS-ACCEDE (valence and arousal only) and keep REELMO for text.
- Every stage should report scores by movie against predict-the-mean and against the stage before it, as the project rules require.

## Conclusion

The two problems that looked separate, weak predictions and unreproducible features, share one fix. Features you extract yourself with open models make inference on a new film possible and are also where the evidence says most accuracy gains come from. The first step, re-embedding the subtitles, is common to both routes and needs nothing you do not already have.

Expectations should stay modest. No route found in the research is likely to take a new film to 0.5. A realistic aim is curves around 0.2 to 0.3 that put the main peaks in the right scenes, with a long-term target near 0.36 as an upper-range estimate. Since no one has published a prediction result on REELMO, a careful, movie-level evaluation of each step would be a contribution in its own right.
