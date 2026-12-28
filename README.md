# Hermes Desk

An independent Linux voice client for [Hermes Agent](https://github.com/NousResearch/hermes-agent), built for the Dell MH3021P USB speakerphone. No Home Assistant, graphical desktop, browser or public listener required. Nothing starts at boot.

**Say “Hey Hermes”, wait for the rising chirp, then ask a question.** Ask follow-ups without a wake phrase while connected. Finish naturally: **“I’m done,” “That’s all I needed, thanks,”** or **“Talk to you later.”** Live gives you a short pause to continue. A bare “thanks” is not a hangup. **“Go to sleep”** and **“end the call”** are still fast commands. The falling chirp marks normal disconnection. If you need immediate privacy, use the physical mute, unplug USB, or stop the process. A spoken stop depends on transcription and is not a privacy switch.

## When to speak

In **full Live** mode, start your question as soon as the rising tone finishes. Desk preloads local audio code before arming; it doesn't keep an idle Live call open. `LISTEN` means Desk is taking your question locally. `READY` means Live is connected; there is no second tone to wait for. The faster cue doesn't make the network or a complex answer instantaneous.

## Quick start

On an x86-64 Linux host with Git, [uv](https://docs.astral.sh/uv/), Python 3.12 and ALSA (`libasound.so.2`), run:

```sh
git clone https://github.com/cl0ud6uru/hermes-desk.git
cd hermes-desk
uv sync --frozen --python 3.12 --no-build
.venv/bin/python -m desk --help
```

These steps install the dependencies and show the commands without starting a microphone or opening a voice session. To use the speakerphone, you also need a compatible local Hermes installation with its `hey_hermes.tflite` wake model. The default voice path uses GPT-Live and requires an eligible sign-in. See [first use](#first-use-on-the-dell-host) and [requirements and checks](#reproduce-the-checks) before connecting.

Keep account credentials in Hermes. Use `desk.local.toml` for local overrides and `.local/` for private files. No account, pairing keys, recordings or model weights are included in this repository.

## Speaker controls from the paired Mac

Open **[Hermes Desk](http://127.0.0.1:18763/)** while the Mac companion and the Dell panel are running. This is a loopback address, not a public website. The [panel setup and operator guide](docs/panel.md) covers pairing, local voice files, launch and stop commands.

1. Adjust **Voice volume** for speech and **Chirp volume** for the rising wake/ready and falling hang-up tones. Both are digital gain, not the system mixer. They start at 3% on a new installation or at your previous shared level. Use the ± buttons for 1% steps. Each is capped at 50% and requires its own confirmation above 10%.
2. **Test chirp** plays just the rising tone. **Test voice** plays a fixed phrase with the selected Piper voice and speed. Each tests its own unsaved level through the Dell without opening the microphone, contacting a provider or saving. **Stop test** interrupts the preview.
3. **Save settings** applies both levels to the next default Live, Piper or wake trial, not one in progress. Set both above zero before listening: a saved mute blocks microphone trials, not the other preview. Voice choice and speed apply to `--piper` only. An explicitly supplied `--config` bypasses the panel and uses its own gain for both channels.

## First use on the Dell host

Run these at the project root on the Linux host as the ordinary account, not on the Mac:

```sh
.venv/bin/python -m desk doctor
```

Doctor checks identity, permissions, the Hermes installation’s local wake model and provider settings without opening either sound endpoint or placing a Live call. Readiness is not proof of a working voice call.

1. **Only when everyone in the room is ready**, try local detection for up to 30 seconds. The network-isolated trial chirps on detection and exits. It does not go to ChatGPT.

   ```sh
   .venv/bin/python -m tools.trial wake-test --seconds 30
   ```

2. For one live call within a 90-second trial, say “Hey Hermes”, pause for the chirp, then try “What color do blue and yellow paint make?” and a follow-up.

   ```sh
   .venv/bin/python -m tools.trial run --seconds 90
   ```

3. For repeated hands-free conversations during an explicitly started hour, add `--repeat --seconds 3600` instead. A spoken hangup returns to **local wake detection** in repeat mode. Stop the entire listener with Ctrl+C. No repeats after provider failure. Each new call starts fresh.

`tools.trial` is for a headless Linux host without direct sound permission. It explicitly invokes `sudo -n /usr/bin/systemd-run` to start a transient, non-root process with the audio group **only for that transient service and its descendants**, a closed device policy allowing the selected Dell sound nodes, no new privileges, no restart and, for timed trials, a hard watchdog. There is no permanent group edit or unit install. The watchdog allows an extra 20 seconds for interpreter startup and cleanup; the trial timer itself covers listening, calls and playback. Do not grant unrestricted passwordless sudo to run this. If the user already has audio permission, replace `-m tools.trial` with `-m desk` (no systemd sandbox in that case). The host must identify exactly one matching USB sound card. Desk never falls back to the system microphone.

## One call with normal Hermes tools

```sh
.venv/bin/python -B -m tools.trial run --full --seconds 90
```

Use this for a supervised ChatGPT Live test in a trusted room. The timer includes local standby. One wake, no re-arming, no alternate provider or configuration; at most 180 seconds. The regular launch without `--full` remains conversation-only.

**Anyone the microphone hears can ask for actions.** There is no speaker verification. The running default Hermes gateway handles delegated speech with its existing model, permissions, tools, skills and memory, not a limited list of voice functions. If normal approvals are disabled, actions can run without a prompt. Desktop-only features may require a connected app. The bridge never answers an approval or clarification for you. It requests cancellation of its own unfinished turn on exit; hanging up cannot undo actions already taken.

A first foreground delegation creates a separate **Hermes Desk** chat. Ordinary delegated transcripts, tools and answers follow ordinary Hermes history and memory settings. If Live asks for a detail before handing off, Desk can include the preceding question once as context with your reply. The chat may show just the reply, such as the name of a city. The answer is sent back to ChatGPT Live for speech. Desk itself does not save audio or print transcripts. Try “Check the current weather in Chicago using live data.” The `HERMES` labels show handoffs and tool completion, not proof the speaker played a correct answer. Live can still answer simple questions directly; try “Ask Hermes…” for an explicit handoff.

### Optional Home Assistant shortcuts (full mode)

The direct ceiling-light shortcut and phone notifications have **no targets by default**. If you use the `ha-mcp` integration, create `home.local.toml` in the project root on the Linux host. Keep it private. Use your own single-device entity IDs and the exact friendly name of the phone notification entity. Omit either target if not needed.

```toml
# Examples only. The light must be named “Ceiling Light” in “Living Room”.
ceiling_light = "light.example_ceiling"
notify_entity = "notify.example_phone"
notify_name = "Example Phone"
```

Missing or invalid targets disable the corresponding direct operation. This does not restrict the tools available to an ordinary full Hermes turn. Keep your existing approval policy; do not relax permissions to enable a shortcut.

Try **“Is the living room ceiling light on?”** or **“Turn off the ceiling light.”** Only clear on/off and status requests for this known light have a shortcut. The native Home Assistant MCP dispatcher runs in the call worker, not through a second model turn. It requires the current default gateway session's tools and matching policy, with approvals already off. No profile or permission is changed. Desk checks room, identity, uniqueness and actual state before acting; if needed it issues one service request, then checks again. The shortcut never replays an uncertain action. Other requests, or an unavailable shortcut before a tool attempt, go through ordinary Hermes. A shortcut result can be used as context on the next turn; it isn't a saved agent exchange.

## On-demand standby with normal Hermes tools

For a trusted room, **only when you want the microphone left on** with the same permissions and history described above, run this once from the Dell project directory:

```sh
.venv/bin/python -B -m tools.trial standby --full
```

This starts one transient listener, not a boot service. Verify `systemctl is-active hermes-desk-standby.service` and look for `LOCAL` in its journal. Between calls, audio stays local to wake detection. An explicitly requested follow-up may still be running. Each “Hey Hermes” opens a fresh Live session; wait for the rising chirp. A spoken goodbye, 30 seconds idle or the 180-second call cap returns to local listening. The speaker is released between calls, and each wake reads the saved volume levels. A failed setup or device error stops the listener rather than retrying a request. Standby has no overall timer. It does not survive reboot.

### Ask for a result after hanging up (full standby only)

- **“Check why the kitchen light is offline and message me when you know.”** One separate **Hermes Desk · Follow-up** chat holds the findings. Desk attempts one generic phone alert through the configured Home Assistant notify entity when a report is ready. No transcript or findings on the lock screen. An HA acknowledgment is not proof of phone delivery.
- **“Check the fan in the background and leave the result in the Hermes Desk chat.”** The report stays in its own chat without a phone alert.

For questions about what another app can do, say **“and message me when you know”** to request a later report. “Check whether the app can run in the background and notify me” stays in the call.

Wait for the spoken acceptance, then say **“I’m done.”** Only a clear, delegated investigation with an explicit later report takes this route. Name the subject in the request for best results. A bare goodbye does not turn ordinary work into a background job. Don't repeat an uncertain request without checking the chat. Repeated identical requests within the same call are suppressed, not across separate calls or restarts.

These text-only workers use normal gateway permissions and history. The investigator is instructed to use read-only checks, not given a separate security sandbox. Desk never approves on your behalf or tries a second delivery route. Two jobs maximum; each has a four-minute turn limit. The listener owns this work, not Live: a normal hangup leaves it running without a voice connection. Stopping standby, a fault or a reboot can interrupt it. There is no scheduled retry.

To **stop listening entirely**:

```sh
sudo systemctl stop hermes-desk-standby.service
```

## What leaves the room

| Stage | Behavior |
| --- | --- |
| Not running | No listening. |
| Armed | A local rolling audio window feeds the bundled Hey Hermes model, not a transcript or an intent classifier. No pre-wake audio is uploaded. False wakes are possible. |
| Connecting, full Live | Microphone input through the end of the local chirp is discarded. Up to eight seconds of **all nearby sound after that cue** can be held in RAM, then sent in order once connected. No audio from standby is sent. Failure, cancellation or buffer overflow drops pending audio instead of retrying. |
| Connected, default | After the rising chirp, **all nearby microphone audio** goes to ChatGPT Live over WebRTC until disconnection. Live may reply directly. To specifically involve the restricted Hermes text worker, try “Ask Hermes…”; watch for the `HERMES • Thinking` label. This depends on Live choosing to delegate. Only the transcript of a delegated request enters that worker, not other desktop conversations. Voice-only answers may not be available to a later delegated turn. No automatic API-key fallback. Subscription allowances apply. |
| Connected, alternatives | Local Whisper recognizes speech. Hermes still uses the signed-in cloud model for answer text. Only the reply text goes to the selected speech provider. Local speech does **not** make the entire assistant offline. |
| End | 30 seconds idle (Live allows up to 2.5 extra seconds for recent speech), a 180-second per-call cap, the overall trial deadline, or a recognized sign-off ends a call. Hard limits, cancellation and faults may interrupt playback. |

Without `--full`, Desk is conversation-only, not permission to run commands, share previous private chats or control the home. There is no voice authentication; anyone nearby could wake it. No routine recording or transcript log is requested. Remote providers have their own handling and retention policies. Audio buffers and restricted call history live in process memory. See above for normal Hermes history in `--full` mode. The software status and cues are independent of the Dell LEDs. Hardware mute behavior, room pickup and echo cancellation must be checked on the actual speakerphone.

## Choose a voice without changing Hermes

The default `desk.toml` selects `gpt-live`. `--config FILE` overlays explicit settings on it. Returning to the default takes no credential or profile changes. Missing credentials or unreachable services stop the trial, not switch providers.

- **ChatGPT Live:** natural duplex audio on the subscription connection. The WebRTC negotiator runs inside the installed Hermes Python environment. Only the WebRTC answer crosses back to Desk; Desk requests the subscription route only and implements no API-key fallback. Does not require or modify the desktop voice-mode setting.
- **Piper from the panel:** `.venv/bin/python -m tools.trial run --piper --seconds 90` uses the saved voice, speed, and volume for one trial. The temporary synthesis service runs on loopback. Wait for the short greeting to finish before saying “Hey Hermes”. Voice recognition and speech run locally; the answer still uses the signed-in cloud text model. This command, unlike **Test voice**, opens the microphone.
- **Custom local speech:** use `--config examples/local.toml`. The server must accept an OpenAI-style `POST /v1/audio/speech` JSON body (`input`, `voice`, `model`, `response_format: wav`) and return PCM WAV. Use loopback or a trusted private numeric address; plain HTTP over the LAN is not confidential. Use TLS or keep it on loopback. The included optional Piper reference server binds only to `127.0.0.1`, with no request log. It does not authenticate other local users; run it only while needed on a trusted host. In one terminal run `.venv/bin/python -m tools.piper_server .local/voices/en_US-ljspeech-medium.onnx`, then in another run `.venv/bin/python -m tools.trial run --config examples/local.toml --seconds 90`. Stop the server with Ctrl+C.
- **ElevenLabs:** copy `examples/elevenlabs.toml` to the ignored `desk.local.toml` and set your voice ID. Privately supply `ELEVENLABS_API_KEY` in the client environment; do not put it in TOML, the command line or chat. For a scoped trial, the launcher does not forward shell secrets: use `--config desk.local.toml --elevenlabs-key-file /absolute/private/path`. Only the unprivileged client reads that file. It must be yours, mode 600, not a symlink, outside the repository, and contain only your key. The path is visible in process arguments; the key is not. ElevenLabs can incur charges. Both alternative speech paths use English recognition, turn-based input and playback, not Live-style overlap. Wait until the answer finishes before speaking again.

## Natural hangup

Live and the alternative voices use only the current user's transcript to decide when to disconnect, never the assistant’s reply. Live waits about 0.9 seconds after the last transcript fragment (up to 1.5 for continuing speech) for a possible sign-off. A follow-up can cancel it. Explicit `stop_phrases` keep their faster path. This cannot undo actions that already ran.

For paraphrases the Dell uses a small local sentence model to compare a complete utterance against contrasting examples in `desk/signoff.toml`. Ambiguous matches stay on the line. The model adds no network calls or transcript logging. On a fresh install, fetch its two pinned Apache-2.0 [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) files once as the ordinary user before starting Desk:

```sh
.venv/bin/hf download sentence-transformers/all-MiniLM-L6-v2 \
  onnx/model_quint8_avx2.onnx tokenizer.json --local-dir .local/signoff \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
```

`Hangup: local meaning + commands` at startup confirms the checked weights loaded. Missing or invalid files leave basic goodbyes and the configured stop commands operational. No automatic downloads. Standby still listens only for the wake phrase between calls.

## Measure a wake without another test call

From the project directory, use the listener's existing fixed status markers:

```sh
sudo -n journalctl -u hermes-desk-standby.service -b -n 120 -o json --no-pager | .venv/bin/python -B -m tools.timing
```

Each line is one activation. `wake→listen` ends at the locally drained chirp, `wake→ready` at connection, and `first handoff` covers only the first delegated request until Desk returns text to Live. None measures what you actually heard. A dash means no matching marker (including old versions without `LISTEN`).

## Reproduce the checks

Linux x86-64, Python 3.12, `uv`, `libasound.so.2`, and an installed Hermes environment with its `hey_hermes.tflite` model are required. Use `uv sync --frozen --python 3.12 --no-build` for the locked test environment. If there are multiple installations choose an absolute trusted Hermes venv `bin/python3` path via `HERMES_DESK_PYTHON` for direct runs. The current installation must expose the same subscription-only helper contract. Desk checks returned fallback metadata **after** the request, not before billing. Revalidate the installed helper before live use after upgrades. Use only the default profile; Desk refuses explicit overrides for other profiles and does not change them. The restricted text worker requires a current ChatGPT/Codex sign-in, access to Linux `/dev/shm` for a disposable directory and the selected `openai-codex` text model. It deliberately does not refresh text credentials, auto-switch accounts, load personal memories or invoke the usual tool loop. If auth expires, renew it through Hermes first. Keep the faster-whisper `base` model in the local cache for alternative voices and independent test transcription.

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/python -m tools.generated .local/voices/en_US-ljspeech-medium.onnx
# Optional: real ChatGPT usage with a synthetic caller, never the Dell microphone.
.venv/bin/python -m tools.voice_check .local/voices/en_US-ljspeech-medium.onnx --live
# Alternative: full gateway, generated early speech and a natural sign-off. Creates a real Desk chat.
.venv/bin/python -m tools.voice_check .local/voices/en_US-ljspeech-medium.onnx --live --full
```

The default proof explicitly asks for Hermes and requires one handoff per question. `--natural` exercises ordinary Live replies and reports the actual handoff count, which can be zero. Add `--follow-up` to repeat the answer without restating the original question, or `--local-speech` for real offline recognition, a real subscription text turn, and a temporary loopback Piper server. `--transport-only` uses a clearly labeled fixed test handler instead of the real Hermes agent. Neither test requires access to the sound card. `--save-test-reply NEW_FILE.wav` writes **only** the generated test's return audio; the normal client has no recording option. Model files, credentials, the venv, site overrides and test media are not in the source archive. For Piper use trusted matching `.onnx` and `.onnx.json` files from [the voice repository](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/ljspeech/medium); check licensing for any new voice.

## License

Hermes Desk is licensed under the [MIT License](LICENSE). Third-party dependencies, models, and voices retain their own licenses.
