# valkaama-2010: predicted emotion curves from the subtitles

Words-only ridge + GRU average, trained on 44 REELMO movies (splits/dev_movies.txt). Text features: Qwen/Qwen2.5-Omni-7B, layer 20, context 1536 tokens. The film has no viewer ratings, so these curves cannot be scored; on held-out REELMO movies this model reaches a mean correlation of about +0.23.

- 705 subtitle cues, 186 windows of 30 s, 32 without any speech (there the ridge prediction is the same value every time).
- Values are the predicted fraction of viewers reporting the emotion in that window.
- Ridge penalty 31622.8; GRU epochs 50; mean correlation between the curves of two GRU seeds +0.88; between ridge and the GRU +0.42.

## Range of each curve

| emotion | lowest | mean | highest | REELMO training mean |
|---|---|---|---|---|
| amusement | -0.068 | 0.066 | 0.211 | 0.190 |
| sadness | 0.019 | 0.132 | 0.286 | 0.088 |
| agitation | 0.019 | 0.172 | 0.283 | 0.134 |
| anguish | 0.069 | 0.191 | 0.311 | 0.117 |
| embarrassment | 0.099 | 0.156 | 0.294 | 0.143 |
| tenderness | -0.010 | 0.081 | 0.170 | 0.092 |
| compassion | 0.034 | 0.089 | 0.188 | 0.062 |
| surprise | 0.007 | 0.068 | 0.142 | 0.060 |
| confusion | 0.081 | 0.132 | 0.208 | 0.115 |
| fear | -0.009 | 0.053 | 0.116 | 0.034 |
| contempt | 0.009 | 0.039 | 0.114 | 0.027 |
| amazement | -0.015 | 0.027 | 0.077 | 0.032 |
| anger | 0.010 | 0.036 | 0.101 | 0.022 |
| disgust | -0.024 | 0.026 | 0.061 | 0.033 |
| joy | -0.028 | 0.025 | 0.055 | 0.038 |
| relief | -0.015 | 0.017 | 0.053 | 0.020 |
| admiration | -0.006 | 0.026 | 0.054 | 0.032 |
| excitation | -0.008 | 0.028 | 0.047 | 0.037 |
| disappointment | 0.009 | 0.028 | 0.062 | 0.019 |
| contentment | -0.007 | 0.020 | 0.046 | 0.024 |

## Highest moments of the five emotions the words-only model predicts best

### agitation

| time | predicted | speech in window | dialogue |
|---|---|---|---|
| 1:27:00 to 1:27:30 | 0.283 | 57% | Father? Noo. Nooo!!! You don't exist! / Father??? / No... no... NO...!!! / He poisoned the community. / We don't want you here! / I will protect Valkaama! / You... you were in Ari's flat... |
| 0:30:00 to 0:30:30 | 0.267 | 0% | (no dialogue) |
| 1:32:30 to 1:33:00 | 0.267 | 0% | (no dialogue) |

### sadness

| time | predicted | speech in window | dialogue |
|---|---|---|---|
| 0:15:30 to 0:16:00 | 0.286 | 73% | He just disappeared... / He took the best from me... / And you are still here... / It doesn't make any sense at all. / Magnus! Magnus stay with me! / Don't leave me alone... |
| 1:26:00 to 1:26:30 | 0.283 | 100% | While Ari was sitting there in his dump... and waiting to set off to a better world with you? / And now you are blaming me for his suicide? / I have been writing... / It was already too late. He was already devastated by then. / But together we wanted to... / This should all be different... / Yeah. ... |
| 0:48:00 to 0:48:30 | 0.247 | 77% | Yes, it's your fault! YOU and your BLOODY FATHER! / You've both ruined my life! / Yeah... / If you hadn't involved yourself with this asshole... / If he hadn't fucked you... / We could both have one big problem less right now! / What did I do? I deserve better! |

### amusement

| time | predicted | speech in window | dialogue |
|---|---|---|---|
| 1:07:00 to 1:07:30 | 0.211 | 93% | Even though I'm not a believer, it's sacrilegious what you are saying. / Hey, it was a compliment! / Please, forget it! You are drunk. / We are going back to our tent. Just leave it / (How could Ari give me such a person?) / Hey, I heard that, man! You think I'm not good enough for you and your para... |
| 0:07:00 to 0:07:30 | 0.191 | 70% | I'm not only showing the helpless their path. / I'm saving them! / I'm saving them! / Did you hear me? I'M SAVING THEM!!! / Shit... shit... Sick bastard! |
| 0:04:00 to 0:04:30 | 0.180 | 97% | Sure. Let's talk a little. / Talk? - Why not? / What kind of guy are you? Paying all that money just to witter on? / Who said I only want to talk? / Fuck! I'm not into psychos! / I won't tell you my life-story and I am warning you. Don't try to do anything stupid! / Alright. / So how about, I tell y... |

### tenderness

| time | predicted | speech in window | dialogue |
|---|---|---|---|
| 0:25:30 to 0:26:00 | 0.170 | 90% | Somehow he didn't actually leave me. / He just wasn't around often enough for it... / ... to be like that. / He stopped feeding my dreams. / However. / A few days ago I found out that my biggest wish will never come true. |
| 1:01:00 to 1:01:30 | 0.156 | 73% | And in his choice I put my faith. / You know Lasse... If everything is the way you said... / ... it's probably the best thing that could happen to me. / A real clean slate. / Are you not satisfied with your past life? |
| 0:05:00 to 0:05:30 | 0.147 | 90% | But sometimes it's different. / Then I'm someone special. / And my life makes sense. I'm someone! / So, who are you then? / I'm someone who helps others in their misery. |

### compassion

| time | predicted | speech in window | dialogue |
|---|---|---|---|
| 0:48:00 to 0:48:30 | 0.188 | 77% | Yes, it's your fault! YOU and your BLOODY FATHER! / You've both ruined my life! / Yeah... / If you hadn't involved yourself with this asshole... / If he hadn't fucked you... / We could both have one big problem less right now! / What did I do? I deserve better! |
| 0:15:30 to 0:16:00 | 0.186 | 73% | He just disappeared... / He took the best from me... / And you are still here... / It doesn't make any sense at all. / Magnus! Magnus stay with me! / Don't leave me alone... |
| 1:26:00 to 1:26:30 | 0.165 | 100% | While Ari was sitting there in his dump... and waiting to set off to a better world with you? / And now you are blaming me for his suicide? / I have been writing... / It was already too late. He was already devastated by then. / But together we wanted to... / This should all be different... / Yeah. ... |
