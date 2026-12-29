# The rules

Every rule and number between the robot's camera and its final score. How it moves its legs is in [walk.md](walk.md).

## One look

Four times a second (`--look_every 0.25`) the walk pauses while Qwen looks at the camera picture, 336 by 336 pixels, and answers:

1. **Can you see the target, and is something in the way?** Majority of three answers. A tie counts as no.
2. **Which way should I turn?** A number from -1 (left) to 1 (right), where 1 means 45 degrees. Median of three. Below 0.1 counts as straight on, and the robot keeps the heading it was last given.
3. **Where is the target in the picture?** Skipped if something is in the way. The robot stops if two of three answers put the bottom of the target in the lowest fifth of the picture.

It walks at 1 m/s. With something in the way it slows down the more it turns, to 0.35 m/s at the sharpest.

Answers that can't be read are thrown out. With none left, question 1 counts as not seeing the target, question 2 as straight on, and question 3 as don't stop.

Qwen's answers vary (temperature 1, top-p 0.95, top-k 20), which is why most questions are asked three times. The randomness starts over in every room (`--seed 0`), so the same command gives the same walk.

## Six ways to steer

They all use the same camera and the same walk. `--predictor` picks one.

| `--predictor` | What it remembers | If it can't see the target |
|---|---|---|
| `huggingface` (default) | Nothing. Asks everything in one question | Stops |
| `twopass` | Nothing. Asks about seeing, steering and stopping separately | Stops |
| `history_single` | The last few pictures, otherwise like `huggingface` | Stops |
| `history` | The last few pictures, otherwise like `twopass` | Stops |
| `search` | The last few pictures without the target | Looks around |
| `search_structured` | Written notes on where it has looked and where it last saw the target | Looks around |

They also differ in how they ask:

- `huggingface` and `history_single` ask everything in one question. They stop if no answer can be read, they check for stopping even with something in the way, and the first readable answer can stop the robot on its own.
- `history` and `history_single` also show the 4 pictures before the current one (`--history_size`). In `history`, question 2 still gets only the current picture.
- The others have two options. `--discrete_heading` asks for one of five words instead of a number: left and right count as 0.5, the slight ones as 0.15. `--direct_stop` asks whether to stop, not where the target is.

## When it can't see the target

`huggingface`, `twopass`, `history` and `history_single` stop.

`search` and `search_structured` keep walking at 0.3 m/s and turn the way Qwen says. After 30 looks in a row without the target (`--max_search_steps`) they stop too.

- `search` shows Qwen the last 4 pictures, counting the current one (`--history_size`), and asks once for one of five turns: 13.5 degrees, 4.5 degrees or none, to either side. The turns add up to half a circle at most. It forgets the pictures once it sees the target again.
- `search_structured` puts its notes in the question and takes a turn of up to 45 degrees, median of three. Here straight on means the way the robot is facing now.

The notes hold two things:

- **Directions already explored.** Every direction the robot faced during a look, in steps of 30 degrees. The current one counts, so Qwen always reads that straight ahead is explored. Nothing comes off this list during a walk.
- **Last seen toward.** The way the robot was facing when it last saw the target, which can be up to 45 degrees off from where the target was.

There's also a line for landmarks, which always says none.

If the robot faces within 25 degrees of the last-seen direction and can't see the target, that note is crossed out. This can happen on the very next look, when the target has only just left the picture. `--no_invalidation` turns crossing out off, and `--memoryless` leaves both notes blank.

## The score

A walk ends in one of these ways. The first that fits counts.

| Outcome | When |
|---|---|
| `fell` | Its body dropped below 20 cm. Standing, it's at 32 |
| `bumped` | Any part of it touched something other than the floor, the target included. `touched` says what |
| `out of time` | It was still going after 20 seconds (`--time_limit`) |
| `reached` | It said stop for a full second, within 1 m of the target |
| `stopped too far away` | It said stop for a full second, farther away |

A single look that says stop doesn't end the walk. The robot stands still until its next look and can start walking again.

Distance is measured along the floor, from the middle of the robot to the nearest edge of the target. If the code crashes in a room, the outcome is `error` and the run goes on.

## What to compare with

`--predictor straight` uses no Qwen. It knows where the target is and walks straight there. It reaches the target in all 40 rooms with a clear path and bumps into something in the other 20, so those 20 are where Qwen can show that it steers. No room starts within 1 m of the target, so standing still never scores.
