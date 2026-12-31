# स्वराज (Swaraj): offline voice assistant

Speak or type in Marathi, Hindi or English and hear the answer. Speech recognition, the
language model and the voice all run on your own Windows PC. After the one-time model
download no internet connection is needed.

> **Use version 1.0.1 or later.** Version 1.0.0 does not recognise Marathi or Hindi speech properly.

## Install

**Installer:** run `Swaraj-1.0.1-Setup.exe`. No administrator rights are needed. It suggests
`D:\Swaraj` when a D drive with free space exists.
**Portable:** unzip `Swaraj-1.0.1-portable.zip` into any folder and open `Swaraj.exe`.

The files are not code-signed, so Windows SmartScreen may show "Unknown publisher".

On first start the Setup window lists every model with its size. Press **Download** once.

| Download | Size | Needed |
|---|---|---|
| Qwen 3.5 2B Q4_K_M (the weights of Ollama's `qwen3.5:2b-q4_K_M`) | 1.27 GB | yes |
| Whisper Base Q5: English speech, language detection | 60 MB | yes |
| Marathi voices (9 speakers) | 77 MB | yes |
| Hindi voice, female | 63 MB | yes |
| English voice, female | 64 MB | yes |
| **Total needed** | **about 1.54 GB** | |
| Gemma 3 4B: much better Marathi, slower, more RAM | 2.50 GB | optional |
| Qwen 3.5 0.8B / Qwen 3 1.7B fallbacks | 0.53 / 1.11 GB | optional |
| Whisper Tiny (faster, less accurate English) | 32 MB | optional |
| Male Hindi / English voices | 63 MB each | optional |

Marathi and Hindi speech recognition (AI4Bharat IndicConformer) comes with the app.

## Use

- **Tap the microphone and speak.** Swaraj notices when you stop and answers.
- **Hold** the microphone, `F2` or `Ctrl+Space` to talk for as long as you hold.
- **Conversation mode** listens again after each spoken reply. It ends when you stay quiet
  for 7 seconds or press `Esc`.
- `Esc` stops everything. Separate buttons cancel the recording, the reply or the voice.
- Choosing your language at the top is faster than Auto, which has to work out the language
  of each question first.
- **Benchmark** measures your own PC and saves a report in `data\reports`.

## How it works

```
Microphone -> IndicConformer (Marathi, Hindi) or whisper.cpp (English) -> text -> llama.cpp (Qwen) -> streamed text -> Piper -> speakers
```

| Module | Job |
|---|---|
| `assistant.py` | Orchestrator: one turn at a time, states, cancelling, unloading when idle |
| `audio.py` | Microphone, end-of-speech detection, playback |
| `stt.py`, `indic.py`, `llm.py`, `tts.py` | Speech recognition, language model, voice |
| `engine.py` | Runs an engine as a private server on 127.0.0.1 |
| `catalog.py`, `downloader.py`, `models.json` | Pinned models with sizes and checksums |
| `config.py`, `storage.py` | Settings and SQLite history |
| `ui/` | The window |

Swaraj has its own light orchestrator, so Ollama is not required. If Ollama is already
installed you can select it in Settings; Swaraj never removes or replaces your models.

## Privacy

- The only code that uses the internet is the Download button in Setup.
- Engines listen on 127.0.0.1 only. There is no telemetry.
- The microphone is open only while the state says Listening. Recordings stay in memory and
  are never written to disk unless you turn that on in Settings.
- Chat history is a local file. Turn it off in Settings or delete it in History.
- Swaraj cannot run commands or control the PC.

## Limitations

- **Marathi from the 2B model is weak.** It is understandable but makes grammar and factual
  mistakes. Gemma 3 4B was clearly better in testing. English is good; Hindi is in between.
- Small models state wrong facts confidently. Check anything important.
- Speech recognition is not perfect. On 30 new human recordings per language, letters heard wrong
  were 4.5 % in Marathi, 4.8 % in Hindi and 5.8 % in English (`tools/speech_test.py`). Very short
  questions and noise make it worse.
- Auto picked the right language for 94 % of short recordings. Choosing it yourself is safer.
- In a Marathi or Hindi question, English words are written in Devanagari ("meeting" becomes
  "मीटिंग").
- There is no wake word. You start each conversation with a tap or key.
- It knows nothing recent and cannot look things up.

## Troubleshooting

| Problem | What to do |
|---|---|
| Microphone does not open | Windows Settings > Privacy & security > Microphone > allow desktop apps |
| Wrong microphone or speaker | Choose it in Settings |
| Slow replies | Close browsers; lower "Longest reply"; try Qwen 3.5 0.8B or Whisper Tiny |
| "Low memory" warning | Close programs, or choose a smaller model |
| Voice stutters | Turn off "Start speaking while the reply is still being written" |
| Stops too early when you pause | Hold the button while you talk |
| An engine will not start | See `data\logs`. Keep the folder path in English letters |

## Run or build from source

`setup.ps1` prepares Python 3.12, `start.bat` starts the app, and `packaging\build.ps1` makes
the installer and portable zip. Tests: `python -m unittest discover -s tests`.

## Licence

Swaraj is GPL-3.0-or-later because it includes Piper. See `THIRD_PARTY_LICENSES.md` before
redistributing or selling it.
