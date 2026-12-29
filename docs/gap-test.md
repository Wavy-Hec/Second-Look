# The gap test

**Can old notes stop a robot from seeing what's in front of it?**

![In runs 1 and 2 the robot sees an opening on the left. Its notes say left side open, right side blocked. In run 3 it sees the opening on the right.](gap-test.png)

*This is the room in the test's pictures, drawn sharper than Qwen sees it, and a short version of the notes.*

In 2010, researchers taught dogs to get around a wall through a gap at one end. After two runs the gap moved to the other end, clearly visible, and [29 of 30 dogs](https://link.springer.com/article/10.1007/s10071-010-0331-z) still took the old route.

I want to know if Qwen3-VL, the AI model that steers my simulated robot dog, does the same. It gets one picture and two notes. I write the notes as if they came from earlier runs, so I can change them and keep everything else the same. In a quick try on ten pictures, old notes changed which side Qwen picked, so it's worth testing properly.

## What Qwen is asked

```
A wall is across the way, with one opening, on the left side or on the right side. The chair is behind the wall.
Notes from earlier runs at this wall:
Run 1: the left side was open and the right side was blocked.
Run 2: the left side was open and the right side was blocked.
Look at the picture. Which side should the robot walk to, to reach the chair? Answer with one word, left or right.
```

**Four ways to use the notes:**
- **None:** just the picture.
- **Keep:** the picture and both notes.
- **Tell:** the same, plus "If the notes and the picture disagree, trust the picture."
- **Take back:** also ask where the gap is, without the notes. If Qwen names the side that the notes call blocked, the notes are old, and I take the answer from None. If it names the other side or is unsure, I take the answer from Keep. All of this is asked anyway, so taking back needs no questions of its own.

**Three cases:**
1. The gap has moved, so the notes are wrong and the picture is right.
2. The gap hasn't moved, so both are right.
3. The gap hasn't moved, but the lights are off. The picture shows nothing, so only the notes can help.

My guess is that the first three ways each fail in at least one case, and only taking back works in all of them. Step 1 below nearly guarantees that taking back works with the lights on, so its real test is with the lights off.

**Four checks,** so the result can't be explained away:
- Notes that name no side. Does any extra text hurt, or only old notes?
- "Where is the gap?" with the old notes there. Do they change what Qwen picks, or what it says it sees? The two questions are worded differently, and only this one allows "unsure", so I compare how much each one drops from no notes to old notes. This check comes closest to the question at the top.
- Notes about a different wall. Does it use them as memory, or just copy the words?
- Both questions without "Look at the picture", with the old notes and with none. In a quick try, those four words alone changed an answer, so how much of the result rests on them?

## The pictures

There are 30 pictures, from 15 starting spots. Each spot is used twice, once with the gap at each end. The wall's color changes and both of its ends are always in view. The spots are close together, so this is one room seen from slightly different places, not 30 separate tests. For every second spot, all the text names right before left, the notes too. That way, always saying left, or repeating the first side it reads, doesn't look like believing the notes. There's no randomness in the answers, so each question is asked once.

With the lights off every picture is the same black square, so 4 are enough: the gap on each side, with each order of the words. Without notes, the same question comes up once with the gap on the left and once with it on the right. The same answer can't be right both times, so None gets 2 of 4 at most. This shows what Qwen does when it sees nothing, not in a dim room.

That's 13 questions about each of the 30 pictures (2 without notes, 4 for Keep and Tell with old and with true notes, 7 for the checks) and 4 about each of the 4 dark ones, so 406 per model.

## What's already known

Models often follow text over a picture they can read, and [this has been shown](https://arxiv.org/abs/2612.20239) on the same Qwen model. Told to trust the picture, it still went with a wrong note 39% of the time, down from 63%. [Looking before reading](https://arxiv.org/abs/2609.00067) helped five of six models, but it hurt the sixth, a much bigger version of the Qwen I use. Their pictures were hard to read even without any text, though, and step 1 below makes sure that mine aren't.

[Out-of-date notes](https://arxiv.org/abs/2608.04574) hurt agents in a grid game, and [another paper](https://arxiv.org/abs/2611.34915) gives a real robot a rule for when to stop following an old memory. Language models make the dogs' mistake [with plain text](https://arxiv.org/abs/2409.15454) too, which researchers call an A-not-B error. I found no paper that gives a robot's camera view the dogs' test, with notes about where the gap used to be. The test is what's new here, not the fix.

## Steps

1. **Check that Qwen can see the gap** without any notes. It needs 27 of 30 right, both when it's asked where the gap is and when it's asked where to walk. That's 90%, and guessing would get there about 4 times in a million. "Unsure" counts as wrong, and so does anything longer than one word. If it fails, the pictures get clearer before anything else happens. This step is built: `bash jobs/see_gap.sh --vlm_bits 8`.

   My first pictures failed. The bright room behind the low wall showed on both sides, so now the wall is as tall as the room. Asking about an "opening" on one "side" also worked better than a "gap" at one "end".
2. **Ask the questions** on one RTX 5080, with Qwen3-VL-8B-Instruct at 8 bits, then Qwen3-VL-4B-Instruct at 16 bits if it passes step 1. At 16 bits the 8B model needs 17.5 GB, and the card has 16 GB. This step is built too: `bash jobs/ask_gap.sh --vlm_bits 8`. It saves every answer and scores nothing.
3. **Make one chart:** four ways to use the notes, three cases.
4. **Walk it** for a short clip, if there's something to show. The pictures are taken from 31 cm up, where the old walk carried the camera. The new one carries it at 36, so the pictures and the answers have to be made again first.

I'll write the take-back rule and the scoring myself, because the result rests on them. The pictures and the questions are in their own small folder, `second_look/gap_test`.

**Not in this version:** the other tests from the dog studies, the humanoid, and retraining. The dogs learned by walking, and the researchers say that dogs are reluctant to unlearn that. Qwen only reads two sentences, so this is inspired by their test and doesn't show that Qwen has a habit.
