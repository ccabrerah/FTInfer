# Profiling a warm server with unitrace

`build-unitrace.sh` builds Intel's `unitrace`. To trace only the part that matters (not load, not kernel JIT),
start the server paused, warm it up, then trace one request:

```sh
unitrace -d -h --start-paused --session fti --teardown-on-signal 15 \
  build/fti-server HEAD --host 127.0.0.1 --port 8096 ... > server.log 2>&1 &
python3 tools/perf/decab.py 8096 warm 2 0 256       # warm-up, untraced
unitrace --resume fti
python3 tools/perf/decab.py 8096 traced 0 1 256     # the traced request
unitrace --pause fti
kill -TERM $(pgrep -x fti-server)                   # --teardown-on-signal 15 writes the report
```

`-d` gives per-kernel device time, `-h` host-side API time; the "Device Timing Summary" lands in the
server's stderr. Run the server under the same `prlimit`/`setpriv` wrapper as production if it uses
`FTI_LOCK_HOST`, and pause/resume as the same user.
