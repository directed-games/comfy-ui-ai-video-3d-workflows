# Film toolkit

Post-production tools for films made with the video workflows in this repository. They came out of one production: a
3:50 music video of 90 shots, cut from 230 generated takes (lipsync on `dialogue-ltx25distilled`, movement on
`movement-pikah3`), with the frames from `image-ideogram46-t2i` and `image-ideogram46-edit`.

Every tool in `tools/film/` takes files and writes files. None of them knows about a storyboard, a project folder or a
character, so they work the same from a shell, from a script or from an agent. Each prints what it measured or made;
run any of them with `-h` for its full description.

## The order of work

| Step | Tool | What it gives |
|---|---|---|
| Listen to the song | `listen.py words`, `beats`, `align` | when every word is sung, the beats and bars, where the band drops out, a start and end for every lyric line |
| Audio for a lipsync take | `lead_in_audio.py` | the shot's vocal with a 1.5 s handle before and after, normalised |
| A frame the local image workflows cannot hold | `codex_image.py` | one picture from GPT image through the Codex CLI (outside, paid: read its notes) |
| Look at takes | `sheet.py` | n frames across each clip, with an enlarged crop of a face or a hand |
| Cut the shot out of the take | `trim.py` | start point, length, playback speed, a window on the picture |
| Is the walk too slow? | `walk_cadence.py` | steps per second, from the bob of the head |
| Is the lipsync right? | `sync_lag.py` | frames the mouth is early or late; stretches where the singer stops singing |
| Is it still the same person? | `likeness.py` | similarity to the reference headshot, face size, eye colour, with crops to look at |
| Is the background frozen? | `background_motion.py` | change over time in the side strips of the frame, and a motion map |
| A background of its own | `matte.py`, `plate.py`, `comp.py` | the singer cut out of her take and laid over a background that moves |
| One shot from two takes | `join.py` | a lipsync start and a movement end, colour-matched at the join |
| A match cut that holds | `face_lock.py` | one face at one size and place on screen through several shots |
| The edit | `assemble.py` | shots laid against the song by their cut times and encoded once, with an end card |

`clips.py` and `faces.py` are shared helpers, not tools.

## What each workflow was used for

- **`dialogue-ltx25distilled`** for every shot in which somebody sings. It is fed the vocal stem, not the mix, cut by
  `lead_in_audio.py`; the shot starts 1.5 s into the take. The start frame needs the singer's eyes open and her mouth
  uncovered. Takes come back at 1280x704.
- **`movement-pikah3`** (MiniMax H3) for everything that moves and does not sing: walks, gestures, crowds, and the
  backgrounds for layered shots. 1344x768 from a 16:9 frame, 141 frames (5.9 s). Takes were rendered 3 s longer than
  the shot and cut from inside.
- **`movement-ltx25distilled-i2v`** and **`-flf`** as a second opinion on movement, and for a shot that has to land
  on a given last frame.
- **`image-ideogram46-t2i`** and **`-edit`** for start frames, end frames and plates.

## Two layers for lipsync shots

A lipsync take moves the singer and nothing else. The crowd, the lights and the rain behind her stand still, and
saying otherwise in the prompt does not change it. `background_motion.py` finds those takes (side strips at 0.4 to
0.5, against 4 and up for a picture that is alive). Short shots get away with it; from about 1.3 s a still background
shows.

1. `matte.py frame.png mask.png` cuts the singer out of the start frame.
2. `plate.py wipe` fills the hole roughly; `image-ideogram46-edit` repaints only that patch; `plate.py finish` keeps
   the frame's own pixels outside the hole and says how far the repaint moved the rest.
3. `movement-pikah3` sets the plate in motion, with no end frame and a prompt that describes only what the place does
   and says that nobody walks into the frame.
4. `matte.py take.mp4 matte.mp4` cuts her out of the trimmed lipsync take.
5. `comp.py` lays her over the moving background.

A re-rendered take needs its matte and composite made again. A matte from another take of the same shot does not
fit, and `comp.py` refuses one whose length does not match.

## What the production taught

Image-to-video:

- **The first and last second of a take are the weak ones.** Render longer than the shot and cut from inside.
- **People move slowly.** Walks came back at 0.7 steps a second against a real 1.7 to 2.0. Played at 1.55 to 1.75x
  they read as a calm walk; faster, the cloth and the crowd give the speed-up away. Speeding up a take that was
  prompted as lively reads as erratic: prompt one calm movement and leave it at its own pace.
- **The same seed gives nearly the same motion.** Change the seed to change what happens, not to polish it.
- **A crowd does one move together**, usually between half a second and three seconds in: everyone turns, everyone
  raises an arm. Cut the shot from another window of the take.
- **The model hands its start frame back a little darker and cooler** (gain about 0.98, offset +3 to +5 of 255 per
  channel). Invisible in a single shot; a step at a join. `join.py` measures and removes it.
- **With the start frame given again as the last frame, the take ends where it began.** Leave the last frame out
  for plain image-to-video.
- **A prompt that names a thing tends to get it**, also after "no" and "without". Describe what is there.

Lipsync:

- **The background freezes** (above), and so does a large out-of-focus hand or object in the foreground.
- **Rain painted into a start frame stops**, and water on skin crawls. Rain is a layer of its own, drawn over the
  composite.
- **Pale eyes drift toward blue.** `likeness.py` reads the hue; correct by measurement, not by asking the image model.
- **Some takes leave part of a sung line unsung.** `sync_lag.py` flags them; roll another seed.

Identity:

- **Wide shots are where a face drifts.** Under about 110 px of face height the image model draws the face from the
  prompt, whatever reference it was given. Regenerate the head at close-up size from the reference and lay it back
  in, and check with `likeness.py` and by eye against the reference.
- **Check hands, and count fingers**, in every enlarged frame of a take, not only in the start frame.
- **A reference picture is identity, not setting.** Take the face from it; do not let its place or its outfit leak
  into a shot that is somewhere else.

Editing:

- **Cut times come from the song**, and frame counts from the cut times (`assemble.py`), so ninety shots do not
  drift off the music.
- **One idea, one effect.** An effect in the edit on top of a take that already does the same thing is too much.
- **No single-frame inserts.** A flash of another shot reads as a mistake.
- **A match cut needs the face held to the pixel**, and a walking match cut needs the head-bob in phase as well:
  `face_lock.py` holds the place, the start point and speed in `trim.py` set the phase.
- **Static holds read long.** A shot in which nothing changes feels twice its length.

Working with a running ComfyUI:

- One heavy job at a time. The measuring tools run on the CPU so they can work while it renders.
- Do not send `/free` while the queue has work: it can kill the prompt worker, and the queue then stops until restart.
- Nothing here queues on a ComfyUI that is busy unless told to `--wait`.

## Requirements

`ffmpeg` and `ffprobe` on PATH; Python with `numpy`, `Pillow`, `scipy` and `opencv-python`. On top of that:

| Tool | Needs |
|---|---|
| `likeness.py`, `face_lock.py`, `sync_lag.py` | `insightface` and `onnxruntime` (ComfyUI's Python environment usually has both), the `buffalo_l` models (`--models`, or `INSIGHTFACE_HOME`); `sync_lag.py` also `soundfile` |
| `listen.py words` | `openai-whisper` |
| `listen.py beats` | `librosa` |
| `matte.py` | a running ComfyUI with `birefnet.safetensors` (in `models.json`) and VideoHelperSuite |
| `codex_image.py` | the Codex CLI, logged in |

Vocal and band stems for `listen.py` and `lead_in_audio.py` come from a stem separator; the production used Demucs
(`htdemucs_ft`).

## Not in here

The production's own edit (a glitch on a word, text typed in time with a voice, its credit wording), its shot list
and its storyboard builder belong to that film. So do two tools that are tied to one character and are still to be
generalised: the head pass for wide shots, and the iris colour correction.
