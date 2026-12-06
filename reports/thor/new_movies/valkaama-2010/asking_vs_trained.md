# valkaama-2010: asking Qwen/Qwen2.5-Omni-7B directly, beside the trained words-only curves

186 windows of 30 s (32 without speech), asked in 28 minutes. Ratings are from 0 to 9, one emotion at a time (reelmo.zero_shot.rate); nothing is trained. Watching = picture (2 frames per second at 504x280), sound and the dialogue as text; dialogue = the text only. The film has no viewer ratings, so these numbers say how far the curves agree with each other, not which one is right. On 5 REELMO movies the dialogue-only way of asking scored +0.09 against viewers and the trained words-only ridge +0.24.

## Agreement between the curves (correlation over the windows)

| emotion | watching vs trained | dialogue vs trained | watching vs dialogue | watching: mean rating | watching: range | watching, silent windows: mean |
|---|---|---|---|---|---|---|
| sadness | +0.58 | +0.44 | +0.48 | 2.1 | 0.2 to 6.9 | 1.4 |
| anger | +0.45 | +0.08 | +0.28 | 0.8 | 0.0 to 4.7 | 0.1 |
| confusion | +0.41 | +0.20 | +0.30 | 2.0 | 0.1 to 6.0 | 1.1 |
| amazement | +0.34 | +0.35 | +0.55 | 1.2 | 0.0 to 6.3 | 0.7 |
| anguish | +0.23 | -0.01 | +0.30 | 0.8 | 0.0 to 4.6 | 0.4 |
| tenderness | +0.21 | +0.18 | +0.25 | 1.3 | 0.0 to 7.5 | 0.6 |
| joy | +0.19 | +0.32 | +0.63 | 0.7 | 0.0 to 5.1 | 0.1 |
| compassion | +0.17 | +0.03 | +0.29 | 1.6 | 0.0 to 8.7 | 0.4 |
| surprise | +0.17 | +0.18 | +0.44 | 1.3 | 0.1 to 4.9 | 0.5 |
| excitation | +0.17 | +0.30 | +0.61 | 0.7 | 0.0 to 3.5 | 0.2 |
| amusement | +0.13 | +0.40 | +0.59 | 0.9 | 0.0 to 4.8 | 0.2 |
| admiration | +0.13 | +0.26 | +0.78 | 2.7 | 0.1 to 7.1 | 1.7 |
| relief | +0.08 | +0.07 | +0.37 | 0.8 | 0.0 to 5.4 | 0.2 |
| contentment | +0.05 | +0.19 | +0.49 | 1.1 | 0.0 to 6.4 | 0.6 |
| contempt | +0.03 | +0.02 | +0.21 | 0.6 | 0.0 to 7.7 | 0.1 |
| disappointment | -0.13 | +0.01 | +0.17 | 0.8 | 0.0 to 4.7 | 0.2 |
| embarrassment | -0.19 | -0.11 | +0.31 | 0.5 | 0.0 to 4.5 | 0.1 |
| agitation | -0.21 | -0.13 | +0.35 | 0.8 | 0.0 to 4.0 | 0.2 |
| fear | -0.22 | -0.07 | +0.20 | 0.6 | 0.0 to 7.5 | 0.2 |
| disgust | -0.32 | -0.09 | +0.23 | 0.5 | 0.0 to 5.1 | 0.1 |
| mean | +0.11 | +0.13 | +0.39 | | | |

## Highest moments when watching

### agitation

| time | rating watching | rating dialogue only | trained curve (rank of the window) | dialogue |
|---|---|---|---|---|
| 1:28:00 to 1:28:30 | 4.0 | 1.8 | 0.249 (19 of 186) | What now? / Don't know... Valkaama... Nothing. / We should leave. / And go? Where? |
| 1:00:30 to 1:01:00 | 3.1 | 1.0 | 0.123 (154 of 186) | When I was talking about the destination of our journey a short while ago... / Did you really share the same desire as me? / What are you getting at? / Do you think it doesn't mean as much to me as it does to you? / Good heavens, no. / After all you are a chosen one. / You have been selected by Ari.... |
| 1:19:30 to 1:20:00 | 3.0 | 1.8 | 0.171 (101 of 186) | Lasse! / Yes? / Are you sure, you wanna live here? In this community? / Of course. / And you and Max... / You two can also be part of this idyllic and perfect world. |

### sadness

| time | rating watching | rating dialogue only | trained curve (rank of the window) | dialogue |
|---|---|---|---|---|
| 0:18:00 to 0:18:30 | 6.9 | 3.5 | 0.206 (14 of 186) | Max doesn't need a doll. He needs you! / You mean a lot to him! / Please understand. I have to go. I cannot stay! / Thank you for everything from the bottom of my heart. / I'll be in touch. |
| 0:48:00 to 0:48:30 | 6.4 | 2.5 | 0.247 (3 of 186) | Yes, it's your fault! YOU and your BLOODY FATHER! / You've both ruined my life! / Yeah... / If you hadn't involved yourself with this asshole... / If he hadn't fucked you... / We could both have one big problem less right now! / What did I do? I deserve better! |
| 0:15:30 to 0:16:00 | 5.7 | 3.2 | 0.286 (1 of 186) | He just disappeared... / He took the best from me... / And you are still here... / It doesn't make any sense at all. / Magnus! Magnus stay with me! / Don't leave me alone... |

### amusement

| time | rating watching | rating dialogue only | trained curve (rank of the window) | dialogue |
|---|---|---|---|---|
| 0:31:30 to 0:32:00 | 4.8 | 3.0 | 0.059 (105 of 186) | Yes, truly a noble dog. / Well, he has cost me a fortune. / Life shouldn't be for sale! / I wouldn't have bought a dead dog. / But... Who knows... In some countries they go straight to the pot / They eat dogs in China. / Have you ever been there? / Yes. / And... was it tasty? |
| 0:19:30 to 0:20:00 | 4.7 | 3.0 | 0.031 (150 of 186) | Our date seems like a really bad movie. / What do you mean by that? / Don't get me wrong. I'm serious. / It's just so... absurd. |
| 1:00:00 to 1:00:30 | 3.6 | 4.0 | 0.059 (104 of 186) | Somehow everything is different from in my dreams... / Well I think it's wonderful. / If I only consider... that just yesterday I was in crappy Gothenburg... and now here. / When I was talking about the destination of our journey a short while ago... |

### tenderness

| time | rating watching | rating dialogue only | trained curve (rank of the window) | dialogue |
|---|---|---|---|---|
| 1:14:30 to 1:15:00 | 7.5 | 0.4 | 0.065 (133 of 186) | What happened? For Christ's sake. I am so happy to see you again! / My whole world has fallen apart... / Just calm down first. What happened? |
| 1:19:30 to 1:20:00 | 7.4 | 1.8 | 0.121 (18 of 186) | Lasse! / Yes? / Are you sure, you wanna live here? In this community? / Of course. / And you and Max... / You two can also be part of this idyllic and perfect world. |
| 0:18:00 to 0:18:30 | 7.2 | 0.4 | 0.120 (20 of 186) | Max doesn't need a doll. He needs you! / You mean a lot to him! / Please understand. I have to go. I cannot stay! / Thank you for everything from the bottom of my heart. / I'll be in touch. |

### compassion

| time | rating watching | rating dialogue only | trained curve (rank of the window) | dialogue |
|---|---|---|---|---|
| 0:32:30 to 0:33:00 | 8.7 | 0.7 | 0.081 (100 of 186) | So, how long have you been travelling around? / About 5 years. But every now and then I return to Gothenburg. / So... probably... you experienced a lot. / Good things and bad things. / So maybe you can show me some pictures of China. |
| 0:05:00 to 0:05:30 | 8.0 | 2.0 | 0.123 (23 of 186) | But sometimes it's different. / Then I'm someone special. / And my life makes sense. I'm someone! / So, who are you then? / I'm someone who helps others in their misery. |
| 0:27:30 to 0:28:00 | 7.9 | 1.5 | 0.108 (42 of 186) | I'm ready then. / Drink this. / I'm with you. |
