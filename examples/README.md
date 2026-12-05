# examples/

Put short, self-filmed clips here so anyone cloning the repo can reproduce a run.

## What to record

| file | movement | camera |
|---|---|---|
| `squat_side.mp4` | 5 bodyweight squats | side view, 3–5 m, hip height |
| `pushup_side.mp4` | 5 push-ups | side view, low angle, whole body in frame |

Keep each clip under 15 s and under 5 MB so the repository stays light.

## Filming checklist

1. Whole body in frame for the entire movement, including feet and hands.
2. Fixed camera — no panning, no zooming.
3. Even, diffuse lighting; plain background.
4. Clothing that contrasts with the background.
5. One person in frame.
6. Say the intended movement out loud at the start if you plan to publish the clip.

## If you cannot film yet

The pipeline can be exercised end to end without a video only up to the pose stage;
everything downstream is unit tested in `tests/`. A quick sanity run of the maths:

```bash
pytest -q
```

The first real clip is worth more than a hundred synthetic ones — film it as soon as
you have a phone and a tripod.
