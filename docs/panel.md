# Hermes Desk · private speaker panel

## Use

On the paired Mac, open **http://127.0.0.1:18763/**. If the helper is not running, double-click `~/Applications/Hermes Desk.command` in Finder. Keep Tailscale on; when started manually, leave its Terminal window open. This is not a startup item. Stop a manually started companion with Control-C. Closing a browser tab alone does not kill the companion, end a separate voice trial, or stop an in-flight sample. Use **Stop test** for that sample.

The test buttons play unsaved drafts on the Dell. Neither calls ChatGPT, ElevenLabs or any other hosted model. The microphone badge reflects the Dell ALSA capture stream on the last state read, not the physical mute LED and not the Mac microphone. The panel will not play when capture is active, the speaker is busy, device identity is ambiguous, or the status is unknown. Playback ends after the output drains. Completion means the device accepted the output, not that anyone confirmed the room loudness.

- **Test phrase:** greeting, sound check, or longer sample. Only those fixed texts are allowed. There is no free-text or uploaded-audio endpoint.
- **Voice volume** applies to spoken replies and **Test voice**. **Chirp volume** applies to the wake/ready and hang-up tones. **Test chirp** uses the actual rising tone, with no Piper synthesis. Both are digital levels (0–50% in 1% steps). Each preview uses only its own level and confirmation above 10%. At zero that preview is disabled. Saving requires confirmation for each level above 10%.
- **Voice & speed:** select a locally verified model and 0.75–1.25×. **Save settings** stores `voice`, `speed`, `volume` and `chirp_volume` in `.local/panel/audio.json` (owner only, atomic replace). New installations start at 3% for both levels. Older files inherit the shared gain for both until the next explicit save. No sound is produced by saving. Unsaved drafts disappear on reload. Concurrent edits use a revision check.
- **Next session:** the default Desk run and local wake test pick up saved levels. `run --piper` also applies the voice and speed. An explicit `--config` bypasses the panel and uses its gain for both. Saving either level at zero blocks ordinary microphone trials to avoid silent listening. Volume and mute are not physical kill switches. Use hardware mute or unplug for immediate privacy.

## Dell operator commands

From the project root as the normal Linux user with the project Python 3.12 venv and installed voices:

```sh
# Standalone on the Linux host (no remote peer):
.venv/bin/python -B -m tools.panel
# OR, paired: replace both addresses with the already verified Tailscale IPv4 addresses:
.venv/bin/python -B -m tools.panel --pair DELL_TAIL_IP MAC_TAIL_IP
# Readiness on the Dell, no playback or microphone:
systemctl show hermes-desk-panel.service -p ActiveState -p DevicePolicy -p DeviceAllow -p IPAddressAllow
# Run this HTTP check on the Mac in paired mode, or on Linux in standalone mode only:
curl --noproxy '*' -fsS http://127.0.0.1:18763/api/state
# Stop this panel, not the gateway:
sudo -n systemctl stop hermes-desk-panel.service
```

`systemd-run` starts a transient, non-root service, with no automatic restart or boot installation. It needs a permitted launch, not a permanent change of user groups. Do not add broad sudo access for this. The service and descendants have a closed device policy: the selected Dell control and playback nodes only, no capture PCM. Home is masked with selected read-only mounts (code, venv, interpreter, models, and paired credentials if needed); only the panel preferences directory is writable there. IP filtering limits the service to the named Mac in paired mode or loopback in standalone mode. There is no Home Assistant or Hermes gateway dependency. If the speaker is unplugged, recheck the card number before restarting the panel; the policy is bound to the original card.

In paired mode the only browser listener is `127.0.0.1:18763` on the Mac. The Dell only makes outbound connections to its paired Mac and never falls back to a local HTTP listener. Running the Dell without `--pair` is a separate, standalone option with Linux loopback only. Do not point a reverse proxy, tunnel, or public port at the browser listener. Use a trusted single-user machine: local programs/users on the computer running that listener can control the panel. The UI checks exact Host and Origin, a per-process request token for writes and a bounded JSON schema. These protect against unrelated websites, not malicious local software. A paired Mac additionally accepts TLS on **its Tailscale address only**, port 18764. The Dell dials out to it; neither the LAN nor the public internet needs a new web endpoint. The peer protocol is one request per mutually authenticated socket; no forwarding to arbitrary addresses, no browser cookies or Authorization headers, and no automatic retry of playback requests. The Mac exposes only the local page, state, save, test and stop. Do not pair untrusted hosts.

## Pairing or renewal

Use separate private keys generated **on each computer**. Renew before expiry (one year); never send private keys to the other machine, a browser, the repository, or chat. Use new files when renewing, verify both public certificates independently, then replace only this pair’s files when the panel is idle. No global trust-store changes. The paired launcher needs Python 3.9+ with TLS; use OpenSSL supporting `-addext` to issue certificates.

1. On the Dell, prepare `.local/link` mode 700 in this project. From that private directory, generate a client certificate. Use a fresh directory to avoid overwriting an existing pair:

   ```sh
   umask 077
   openssl req -new -newkey rsa:2048 -nodes -x509 -sha256 -days 365 -subj /CN=hermes-desk-client -addext basicConstraints=critical,CA:FALSE -addext extendedKeyUsage=clientAuth -keyout dell.key -out dell.pem
   ```
2. On the Mac, from a fresh private directory `~/Library/Application Support/Hermes Desk` mode 700, generate the server certificate:

   ```sh
   umask 077
   openssl req -new -newkey rsa:2048 -nodes -x509 -sha256 -days 365 -subj /CN=hermes-desk-mac -addext basicConstraints=critical,CA:FALSE -addext extendedKeyUsage=serverAuth -addext subjectAltName=DNS:hermes-desk-mac -keyout panel.key -out panel.pem
   ```
3. Exchange only the **public** `dell.pem` and `panel.pem` by a trusted route. Both machines should have both public certificates but just their own mode-600 private key. Compare SHA-256 fingerprints using `openssl x509 -in FILE.pem -noout -fingerprint -sha256` separately on each machine. The companion trusts only the paired leaf, not a public CA list.
4. On the Mac, put the two space-separated IPv4 addresses **Mac first, Dell second** in `hosts` alongside the certificates. Install `tools/desk_mac.py` as `~/Applications/Hermes Desk.command`, mode 700. Use `--no-open` for a headless launch. Launch the Dell with the **Dell first, Mac second** `--pair` arguments. Both must have Tailscale connected.
5. Verify the Mac loopback API displays the settings saved on the Dell (`.venv/bin/python -B -c 'from desk.preferences import load; print(load())'`). Check that `ss -ltn 'sport = :18763'` has no listener on the Dell. Check the settings before playing; the panel never autoplays. If disconnected, check pairing and Tailscale and reload. Never expose the panel more widely to repair connectivity.

## Voice files

The [pinned Piper voice repository](https://huggingface.co/rhasspy/piper-voices/tree/6992629d6fdfcf57cbf19cae34e747a532a390f6/en) contains separate English ONNX files and matching `.onnx.json` metadata. Place only the chosen pairs in `.local/voices/`. `desk/preferences.py` checks both hashes before listing a voice and again before loading. No model is downloaded at startup. At the project root, check installed IDs without opening audio:

```sh
.venv/bin/python -c 'from desk.preferences import installed; print(list(installed()))'
```

Review each model card and dataset terms before redistributing or using commercially. The following are local choices for personal use; the weights are not committed here:

- [LJ / LJSpeech](https://huggingface.co/rhasspy/piper-voices/tree/6992629d6fdfcf57cbf19cae34e747a532a390f6/en/en_US/ljspeech/medium): `en_US-ljspeech-medium.onnx` (public-domain dataset).
- [Ryan](https://huggingface.co/rhasspy/piper-voices/tree/6992629d6fdfcf57cbf19cae34e747a532a390f6/en/en_US/ryan/medium): `en_US-ryan-medium.onnx` (CC BY-NC-SA 4.0 dataset; non-commercial).
- [Alba](https://huggingface.co/rhasspy/piper-voices/tree/6992629d6fdfcf57cbf19cae34e747a532a390f6/en/en_GB/alba/medium): `en_GB-alba-medium.onnx` (CC BY 4.0 dataset).
