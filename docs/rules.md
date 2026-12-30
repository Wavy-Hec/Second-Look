# The rules

The rules and numbers between the robot's camera and its final score. How it moves its legs is in [walk.md](walk.md).

## One look

Five times a second (`--look_every 0.2`) the simulation waits while Qwen3-VL-8B looks at the camera picture and answers:

1. **Can you see the target, and is something in the way?** Majority of three answers. A tie counts as no, and so does anything the answer leaves out.
2. **Where is the target in the picture?** Three boxes around it. The question also tells Qwen whether the path is clear or blocked, going by question 1.
3. **Where is everything on the floor?** Three lists of boxes. This question doesn't mention the target, because Qwen then takes other things for it.

The picture is 640 by 640 pixels, which Qwen takes in as 400 pieces of 32 by 32. At 320 by 320 it got a quarter of the pieces, and in a quick try it missed more things.

The boxes decide two things:

- **Which way to go.** Toward the middle of the target's box, the median of three, or around what's in the way. The next section has the details.
- **When to stop.** When two of the three boxes reach into the lowest fifth of the picture, even with something in the way. The floor there is 60 cm from the camera, so 92 cm from the robot's middle. That's just inside the 1 m that counts as reached.

It walks at 1 m/s. When it goes around something it slows down the more it turns, to 0.35 m/s at 45 degrees.

Answers that can't be read are thrown out. With none left, question 1 counts as not seeing the target. A list for question 3 that can't be read counts as an empty floor. A box without any width, such as 0, 0, 0, 0, doesn't count for the turn. Without a box the robot keeps going the way it was last told.

Qwen's answers vary (temperature 1, top-p 0.95, top-k 20, at most 512 tokens), which is why most questions are asked three times. The randomness starts over in every room (`--seed 0`). Squeezing the model with `--vlm_bits 8` or `4` can change its answers, so only compare runs with the same setting.

## How it goes around things

This is `--steer_by map`, the default. At every look, the code turns each of the three lists into a small map of the floor:

1. **Where a thing stands.** A box ends where the thing meets the floor, so the lower it ends, the nearer the thing is. The camera is 36 cm above the floor. When it's level, the bottom of the picture is 36 cm away, and halfway down to there is 72 cm. The robot's nose tips up and down by a few degrees while it walks, and the code makes up for that, because a tip of 4.5 degrees would turn 2 m into 3.6 m. A real robot has a sensor for it. The left and right side of the box say how far the thing reaches to each side. Boxes that end higher up than 7 m away are left out.
2. **What could be in the way.** Only things that are nearer than the target. The target is in the list too. A box counts as the target when the part it shares with the target's box is at least half of all that the two cover together.
3. **Which ways there are.** Straight to the target, or past the left or right edge of any thing, with 50 cm to spare. The robot itself reaches 22 cm to each side.
4. **Which one it takes.** Straight to the target if that stays 50 cm clear of everything. If it doesn't, the clear way closest to where it was already going, so it doesn't change sides whenever a box wobbles. At the first look, that's the clear way closest to the target. "Closest" is measured across the picture, not in degrees. That counts a sharp turn as farther off, so the robot prefers the side it already faces.
5. **The middle one of the three.** Each list gives a way, and the robot takes the one in the middle, so one bad list can't decide. In four real runs, more than half of what only one list had was nothing to go around: a rug, a window, a painting, the walls, or even the whole floor.

The picture ends at 45 degrees to each side, but it's flat, so halfway to its edge is 27 degrees, not 22.5. All angles are from the camera, which is 32 cm in front of the robot's middle. So with a target that's close and off to the side, the robot turns a few degrees too far.

What it can't do:

- It forgets a thing as soon as that leaves the picture, even if the robot is still next to it. The 50 cm have to be enough for that. Past something wider than about a meter they sometimes aren't, and the robot turns back too early and bumps into it. The 60 rooms only have small things in the way.
- It's only used while the target is in view, not when the robot is searching. Right in front of something wide, the way around can turn the robot so far that the target leaves the picture. Then it stops there, or it starts to search and can walk into the thing, depending on the navigator.
- It can't tell a rug from a thing that stands in the way. Question 3 tells Qwen to leave out rugs, but if two lists have one anyway, the robot goes around it. None of the 60 rooms has one.
- If one list misses a thing and the other two pass it on different sides, the middle way leads straight at it until the next look.

## Other ways to turn and stop

Before, Qwen gave the turn itself. In a quick try it was much better at saying where something is than which way to turn, so now the code works out the turn. One more rule changed with it. The navigators that ask step by step used to walk on while something was in the way, even right next to the target, and now they stop. The old questions are still there to compare with:

- `--steer_by box` leaves out question 3 and walks straight at the target's box, whatever is in the way.
- `--steer_by number` asks Qwen for a turn from -1 (left) to 1 (right), and cuts off anything beyond that. A turn of 1 is 45 degrees, but Qwen isn't told that. Median of three. Below 0.1 counts as straight on, and the robot keeps the heading it was last given.
- `--steer_by word` asks for one of five words. Left and right count as 0.5, the slight ones as 0.15.
- `--stop_by question` asks whether to stop, and tells Qwen that means within about 1 meter. Two of three answers have to say yes.

With `box`, `number` and `word`, the robot slows down on a turn when question 1 says that something is in the way. With the map it goes by the map.

## Six ways to look and remember

They all use the same camera and the same walk. `--navigator` picks one.

| `--navigator` | What it remembers | If it can't see the target | Old name |
|---|---|---|---|
| `one_question` | Nothing. Asks questions 1 and 2 at once | Stops | `huggingface` |
| `one_question_history` | The last 4 pictures | Stops | `history_single` |
| `step_by_step` | Nothing. Asks questions 1 and 2 one after the other | Stops | `twopass` |
| `step_by_step_history` | The last 4 pictures | Stops | `history` |
| `search_pictures` | The last 4 pictures without the target | Looks around | `search` |
| `search_notes` (default) | Notes on where it has looked and where it last saw the target | Looks around | `search_structured` |

- The first two ask for a turn even when the box decides it, and throw out an answer if its turn or its box can't be read. With none left, the robot stops.
- Question 3 is the same for all six and only gets the current picture. With `step_by_step_history`, that also goes for the question for a turn or a word.
- `--history_size` changes the 4. For `search_pictures` it counts the current picture too.
- `--steer_by word` and `--stop_by question` need a navigator that asks step by step. That's all but the first two.
- The old names are from [the older version](setup.md#the-older-version) of this repo.

## When it's searching

The robot keeps walking at 0.3 m/s and turns the way Qwen says. After 30 looks in a row without the target (`--max_search_looks`) it stops.

It doesn't search when it has just stopped at the target. With the camera almost under a chair's seat, Qwen may not see a chair anymore, and a search would walk the robot into it. That happened in a run with a look only every 0.4 seconds. So the robot stays where it is until it sees the target again. If what it stopped at wasn't the target, that mostly ends the run as `stopped too far away`, even if a search could still have found the target.

**`search_pictures`** asks once for one of five turns: 13.5 degrees, 4.5 degrees or none, to either side. The turns add up to half a circle at most. It forgets the pictures once it sees the target again.

**`search_notes`** puts its notes in the question and asks for a turn from -1 (left) to 1 (right), where 1 is 45 degrees. Median of three. Below 0.1 counts as straight on, which here means the way the robot is facing now. The notes hold two things, both in degrees from the way it's facing:

- **Directions already explored,** nearest first. Every direction the robot faced during a look, in steps of 30 degrees. The current one counts, so Qwen always reads that straight ahead is explored. Nothing comes off this list during a run.
- **Last seen toward.** Which way the target was when the robot last saw it. With `--steer_by number` and `word` it's the way the robot was facing then.

Within 15 degrees they say "straight ahead" or "directly behind". There's also a line for landmarks, which always says none.

If the robot faces within 25 degrees of the last-seen direction and can't see the target, that note is crossed out. `--keep_notes` turns crossing out off, and `--empty_notes` leaves both notes blank.

## The score

A run ends in one of these ways. The first that fits counts.

| Outcome | When |
|---|---|
| `fell` | Its body dropped below 20 cm. Standing, it's at 32. Checked after each look |
| `bumped` | Any part of it touched something other than the floor, the target included. Checked at every step of the physics, 500 times a second. `touched` says what it was |
| `out of time` | It was still going after 20 seconds (`--time_limit`) |
| `reached` | It said stop for a full second, within 1 m of the target |
| `stopped too far away` | It said stop for a full second, farther away |

A single look that says stop doesn't end the run. The robot stands still until its next look and can start walking again.

`why_stopped` says why: `target close`, `target out of view` or `searched too long`. Losing sight of the target within 1 m of it still counts as `reached`.

Distance is measured along the floor, from the middle of the robot to the nearest edge of the target. The edge is that of the smallest rectangle around it, so for the round trash can it's up to 7 cm closer than the rim.

Chairs, tables and bookshelves have invisible panels, such as between the legs. So the robot can bump into something its camera doesn't show.

If the code crashes in a room, the outcome is `error` and the evaluation goes on.

## What to compare with

`--navigator straight` uses no Qwen. It knows where the target is, walks straight there and stops within 1 m. It reaches the target in 41 of the 60 rooms: all 40 with a clear path, and `table_10`, where it just fits past a trash can. In the other 19 it bumps into what's in the way, so those are the ones that take real steering. No room starts within 1 m of the target, so standing still never scores. I haven't tried Qwen in all 60 rooms with this version yet, so its number is still missing.

`results.json` says for each room what's `in_the_way`: a trash can in 12 rooms, a cardboard box in 8 and nothing in 40.
