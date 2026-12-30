# gesture

Recognises hand gestures in short clips: `left` and `right` are wide swipes, `nudge_left` and `nudge_right` are short ones.

    python -m gesture.prepare                                # data/ -> cache.npz
    python -m gesture.train                                  # tries both kinds of input, keeps the better one
    python -m gesture.predict --images DIR --out FILE.json   # {"clip_0001": "left", ...}

The network always sees 12 frames that cover 0.8 seconds. `train` compares two kinds of input on the validation split:
`frames` (the pictures as they are) and `changes` (the difference between each frame and the one before). The choice is
stored in `weights.pt`.

## Data

Every clip is a folder with `frame_1.png`, `frame_2.png` and so on, and a file `clip.json` with the frames per second. Some
cameras deliver 15 and some 30. All clips last 0.8 seconds. `data/clips.csv` has the gesture of every clip and the recording it
was cut from. During one recording a person repeats the same gesture in front of the same wall.
