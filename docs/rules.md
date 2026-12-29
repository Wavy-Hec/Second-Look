# The rules

The rules and numbers between the robot's camera and its final score. How it moves its legs is in [walk.md](walk.md).

## One look

Five times a second (`--look_every 0.2`) the simulation waits while Qwen3-VL-8B looks at the camera picture, 320 by 320 pixels, and answers:

1. **Can you see the target, and is something in the way?** Majority of three answers. A tie counts as no, and so does anything the answer leaves out.
2. **Where is the target in the picture?** Three boxes around it.

The boxes decide two things:

- **Which way to turn.** Toward the middle of the box, the median of three. The picture covers 45 degrees to each side, so a place in the picture is an exact angle.
- **When to stop.** When two of the three boxes reach into the lowest fifth of the picture.

It walks at 1 m/s. With something in the way it slows down the more it turns, to 0.35 m/s at the edge of the picture. **Nothing asks Qwen to go around things.** It's told that the path is blocked, but the robot still turns toward the target.

Answers that can't be read are thrown out. With none left, question 1 counts as not seeing the target. Without a box the robot keeps going the way it was last told.

Qwen's answers vary (temperature 1, top-p 0.95, top-k 20, at most 512 tokens), which is why most questions are asked three times. The randomness starts over in every room (`--seed 0`). Squeezing the model with `--vlm_bits 8` or `4` can change its answers, so only compare runs with the same setting.

## Other ways to turn and stop

Before, Qwen gave the turn itself. It's much better at saying where something is than which way to turn, so now the code works it out. The old ways are still there to compare with:

- `--steer_by number` asks Qwen for a turn from -1 (left) to 1 (right). A turn of 1 is 45 degrees, but Qwen isn't told that. Median of three. Below 0.1 counts as straight on, and the robot keeps the heading it was last given.
- `--steer_by word` asks for one of five words. Left and right count as 0.5, the slight ones as 0.15.
- `--stop_by question` asks whether to stop, and tells Qwen that means within about 1 meter.

## Six ways to look and remember

They all use the same camera and the same walk. `--navigator` picks one.

| `--navigator` | What it remembers | If it can't see the target | Old name |
|---|---|---|---|
| `one_question` | Nothing. Asks everything at once | Stops | `huggingface` |
| `one_question_history` | The last 4 pictures | Stops | `history_single` |
| `step_by_step` | Nothing. Asks the two questions above | Stops | `twopass` |
| `step_by_step_history` | The last 4 pictures | Stops | `history` |
| `search_pictures` | The last 4 pictures without the target | Looks around | `search` |
| `search_notes` (default) | Notes on where it has looked and where it last saw the target | Looks around | `search_structured` |

- With `one_question`, an answer only counts if every part of it can be read.
- `--history_size` changes the 4. For `search_pictures` it counts the current picture too.
- `--steer_by word` and `--stop_by question` need a navigator that asks step by step. That's all but the first two.

## When it's searching

The robot keeps walking at 0.3 m/s and turns the way Qwen says. After 30 looks in a row without the target (`--max_search_looks`) it stops.

**`search_pictures`** asks once for one of five turns: 13.5 degrees, 4.5 degrees or none, to either side. The turns add up to half a circle at most. It forgets the pictures once it sees the target again.

**`search_notes`** puts its notes in the question and takes a turn of up to 45 degrees, median of three. Here straight on means the way the robot is facing now. The notes hold two things, both in degrees from the way it's facing:

- **Directions already explored,** nearest first. Every direction the robot faced during a look, in steps of 30 degrees. The current one counts, so Qwen always reads that straight ahead is explored. Nothing comes off this list during a run.
- **Last seen toward.** The way the robot was facing when it last saw the target, which can be up to 45 degrees off from where the target was.

Within 15 degrees they say "straight ahead" or "directly behind". There's also a line for landmarks, which always says none.

If the robot faces within 25 degrees of the last-seen direction and can't see the target, that note is crossed out. This can happen on the very next look, when the target has only just left the picture. `--keep_notes` turns crossing out off, and `--empty_notes` leaves both notes blank.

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

`--navigator straight` uses no Qwen. It knows where the target is, walks straight there and stops within 1 m. It reaches the target in 41 of the 60 rooms: all 40 with a clear path, and `table_10`, where it just fits past a trash can. In the other 19 it bumps into what's in the way, so those are the ones that take real steering. No room starts within 1 m of the target, so standing still never scores.
