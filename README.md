# mapperatorinator-burn

Song timing from audio using [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator)'s
super timing generator (V32 model) ported to Rust and [burn](https://burn.dev), running on the
graphics card through wgpu or on the CPU through flex, packaged as a standalone `mapperatorinator`
CLI executable and Rust library.

## CLI usage

```bash
mapperatorinator --version
mapperatorinator --weights timingator-v32-f16.gguf --audio song.wav --device gpu
ffmpeg -i song.ogg -ac 1 -ar 16000 -f wav - | \
  mapperatorinator --weights timingator-v32-f16.gguf --audio - --device gpu --progress
```

- `--weights <path>`: path to the pruned V32 GGUF weights file.
- `--audio <path>`: path to a WAV file (16-bit PCM, 24-bit PCM, or 32-bit IEEE float, any sample
  rate or channel count), or `-` to read a WAV stream from stdin.
- `--device <gpu|cpu>`: inference device (defaults to `gpu`). When `gpu` is selected and no
  hardware graphics card is available, stdout emits `{"no_gpu":true}` and the process exits with
  status `2` before reading audio or weights.
- `--progress`: emit NDJSON progress lines (`{"progress":{"done":16,"total":200}}`) on stdout while
  decoding windows.
- Final stdout JSON line:
  ```json
  {"points":[{"offset_us":1250000,"ms_per_beat":500.0,"meter":4}]}
  ```
- Errors are written to stderr with exit status `1`.

## Model weights

The V32 weights pruned to what timing reads, bundled with the tokenizer in one GGUF file:

```
https://huggingface.co/cnf3rd/timingator-v32-f16-gguf/resolve/main/timingator-v32-f16.gguf
```

415,618,240 bytes, SHA-256 `8554fca86c384d633442205a20f48b1072a1c842d82e2346bfc80e0811fd2792`.

## Licence

MIT — see `LICENSE` and `NOTICE` for upstream provenance.

## Building & testing

```bash
just ci
just dist
```
